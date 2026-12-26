//! Keep a silent streaming response alive while the ordinary request
//! cancellation path remains active.
//!
//! Port of `zig/src/server/stream_live.zig` (36 lines). The Zig `Conn`,
//! `Out` vtable and `Testing.after_due_beat` observer become a pure timing
//! decision plus an injected send closure; the socket write and cancellation
//! hook stay in the axum streaming layer (`keepalive_delta` carries the
//! empty-delta beat).

/// The stream was closed; an event could not be delivered.
///
/// Upstream: `error{Closed}` (stream_live.zig:23).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Closed;

/// Whether a keepalive is due and may be sent now: there is a stream and its
/// keepalive, `every_ns` is positive, the stream has been silent at least
/// `every_ns`, and the response open has completed when tracked.
///
/// Upstream: `Gone.beat`'s guards (stream_live.zig:24-31).
#[must_use]
pub fn due(every_ns: i128, silent_ns: i128, has_keepalive: bool, opened: Option<bool>) -> bool {
    if !has_keepalive || every_ns <= 0 || silent_ns < every_ns {
        return false;
    }
    opened != Some(false)
}

/// A keepalive if the stream has been silent long enough; a failed write
/// means the client left (`Err(Closed)`). True when the beat was sent.
///
/// Upstream: `Gone.beat` (stream_live.zig:23).
///
/// # Errors
/// [`Closed`] when the keepalive write fails.
pub fn beat(
    every_ns: i128,
    silent_ns: i128,
    has_keepalive: bool,
    opened: Option<bool>,
    send: impl FnOnce() -> Result<(), Closed>,
) -> Result<bool, Closed> {
    if !due(every_ns, silent_ns, has_keepalive, opened) {
        return Ok(false);
    }
    send()?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the beat fires only when due and opened, and a failed
    /// write is reported as `Closed`.
    #[test]
    fn the_beat_waits_for_the_period_and_an_opened_response_and_reports_a_closed_write() {
        let mut sent = 0u32;
        // no stream/keepalive: never sends
        assert_eq!(beat(10, 20, false, None, || Ok(())), Ok(false));
        // zero/negative period: never sends
        assert_eq!(beat(0, 20, true, None, || Ok(())), Ok(false));
        assert_eq!(beat(-1, 20, true, None, || Ok(())), Ok(false));
        // not silent long enough
        assert_eq!(beat(10, 9, true, None, || Ok(())), Ok(false));
        // before the response open completed
        assert_eq!(beat(10, 20, true, Some(false), || Ok(())), Ok(false));
        assert_eq!(sent, 0);
        // due: one write
        assert_eq!(
            beat(10, 10, true, None, || {
                sent += 1;
                Ok(())
            }),
            Ok(true)
        );
        assert_eq!(sent, 1);
        assert_eq!(
            beat(10, 10, true, Some(true), || {
                sent += 1;
                Ok(())
            }),
            Ok(true)
        );
        assert_eq!(sent, 2);
        // a failed write is the client leaving
        assert_eq!(beat(10, 10, true, None, || Err(Closed)), Err(Closed));
        assert!(due(1, 1, true, None));
        assert!(!due(1, 0, true, None));
    }
}
