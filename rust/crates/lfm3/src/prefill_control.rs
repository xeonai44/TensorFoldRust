//! Chunk-boundary cancellation, background yield and completed prompt progress.
//!
//! Port of `zig/src/families/lfm3/prefill_control.zig` (20 lines): the four
//! helpers `prefill_steps.zig` and the LFM3 Metal backend share.

use tensorfold_lanes::{Error, Stream};

/// Refuse a cancelled stream before its next chunk, keeping the completed rows.
/// Upstream: `prefill_control.zig:2  pub fn cancelled`.
///
/// # Errors
/// [`Error::Cancelled`] when the request was cancelled between chunks.
pub fn cancelled(stream: &mut Stream<'_>, at: usize) -> Result<(), Error> {
    if stream.is_cancelled() {
        stream.keep_interrupted_prefill(at as u32);
        return Err(Error::Cancelled);
    }
    Ok(())
}

/// Refuse a cancelled stream, or a background pass yielding at a chunk start;
/// either way the completed prefix is kept.
/// Upstream: `prefill_control.zig:8  pub fn before`.
///
/// # Errors
/// [`Error::Cancelled`] or [`Error::Yielded`].
pub fn before(stream: &mut Stream<'_>, at: usize) -> Result<(), Error> {
    cancelled(stream, at)?;
    if stream.yields() {
        stream.keep_interrupted_prefill(at as u32);
        return Err(Error::Yielded);
    }
    Ok(())
}

/// Record completed prompt rows in `fill_at`.
/// Upstream: `prefill_control.zig:15  pub fn completed`.
pub fn completed(stream: &Stream<'_>, at: usize) {
    stream
        .fill_at
        .store(at as u32, std::sync::atomic::Ordering::Relaxed);
}

/// Refuse a stream cancelled before its pass finishes.
/// Upstream: `prefill_control.zig:18  pub fn finished`.
///
/// # Errors
/// [`Error::Cancelled`].
pub fn finished(stream: &mut Stream<'_>) -> Result<(), Error> {
    if stream.is_cancelled() {
        return Err(Error::Cancelled);
    }
    Ok(())
}
