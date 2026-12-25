//! Streaming speech reply helpers: the finish-reason verdict and chunked
//! terminators.
//!
//! Port of `zig/src/server/speech_stream.zig` (153 lines). The HTTP socket
//! loop (`streamReply`, `streamAudio`, `settle`) is the port's async route
//! surface (tracked gap: speech streaming route); the wire terminators and
//! the complete-audio verdict are ported here.

use tensorfold_engine::event::Reason;

/// The empty, complete chunked terminator. Upstream: `last_chunk` (speech_stream.zig:149).
pub const LAST_CHUNK: &str = "0\r\n\r\n";
/// The length-finished chunked terminator. Upstream: `length_chunk` (speech_stream.zig:150).
pub const LENGTH_CHUNK: &str = "0\r\nX-Finish-Reason: length\r\n\r\n";
/// The silence-finished chunked terminator. Upstream: `silence_chunk` (speech_stream.zig:151).
pub const SILENCE_CHUNK: &str = "0\r\nX-Finish-Reason: silence\r\n\r\n";

/// The terminal chunk for a complete stream: silence and length carry an
/// `X-Finish-Reason` trailer, stop is the plain terminator.
///
/// Upstream: `streamReply`'s final `writeAll` choice (speech_stream.zig:64).
pub fn finish_chunk(reason: Reason) -> &'static str {
    match reason {
        Reason::Silence => SILENCE_CHUNK,
        Reason::Length => LENGTH_CHUNK,
        _ => LAST_CHUNK,
    }
}

/// Why a finished synthesis has no complete audio, or None; an empty reply is
/// no fault, length and silence clip it.
///
/// Upstream: `why` (speech_stream.zig:21). The Zig mailbox becomes the
/// reason/message pair.
pub fn why(reason: Reason, message: &str, samples: usize, capacity: usize) -> Option<String> {
    match reason {
        Reason::Stop | Reason::Length | Reason::Silence => {
            if samples > capacity {
                Some("the engine wrote more audio than the reply holds".to_string())
            } else {
                None
            }
        }
        Reason::Cancelled => Some("speech synthesis was cancelled".to_string()),
        Reason::Failed => Some(if message.is_empty() {
            "speech synthesis failed".to_string()
        } else {
            message.to_string()
        }),
    }
}

/// Whether the finished result's published samples disagree with what
/// streamed: "the finished synthesis does not match the audio it published".
///
/// Upstream: `streamReply` (speech_stream.zig:45).
pub fn mismatch(result_samples: usize, sent_samples: usize) -> Option<&'static str> {
    if result_samples != sent_samples {
        Some("the finished synthesis does not match the audio it published")
    } else {
        None
    }
}

/// What a stream sent, when this thread first saw published audio, and when
/// frame 0's own bytes reached the socket.
///
/// Upstream: `Sent` (speech_stream.zig:76).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sent {
    pub samples: usize,
    pub first_ready: i128,
    pub first_written: i128,
}

/// Upstream: `Observed` (speech_stream.zig:119).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Observed {
    pub published: usize,
    pub finished: bool,
}

/// The split point for frame 0's bytes: the first `2 * frame_length` bytes
/// of the chunk go apart so hand-off time does not depend on chunk size.
///
/// Upstream: `streamAudio` (speech_stream.zig:94).
pub fn first_split(first: bool, frame_length: u32, bytes_len: usize) -> usize {
    if first {
        (2 * frame_length as usize).min(bytes_len)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the complete-audio verdict mirrors upstream's `why`.
    #[test]
    fn the_verdict_clips_stop_length_and_silence_and_words_failure_and_cancel() {
        for reason in [Reason::Stop, Reason::Length, Reason::Silence] {
            assert_eq!(why(reason, "", 100, 100), None);
            assert_eq!(
                why(reason, "", 101, 100).as_deref(),
                Some("the engine wrote more audio than the reply holds")
            );
        }
        assert_eq!(
            why(Reason::Cancelled, "x", 0, 100).as_deref(),
            Some("speech synthesis was cancelled")
        );
        assert_eq!(
            why(Reason::Failed, "", 0, 100).as_deref(),
            Some("speech synthesis failed")
        );
        assert_eq!(
            why(Reason::Failed, "codec failed", 0, 100).as_deref(),
            Some("codec failed")
        );
        assert_eq!(mismatch(10, 11), Some("the finished synthesis does not match the audio it published"));
        assert_eq!(mismatch(10, 10), None);
    }

    /// Port-added: the chunked terminators match the stream tests' suffixes.
    #[test]
    fn finish_chunks_carry_the_reason_trailer() {
        assert_eq!(finish_chunk(Reason::Silence), "0\r\nX-Finish-Reason: silence\r\n\r\n");
        assert_eq!(finish_chunk(Reason::Length), "0\r\nX-Finish-Reason: length\r\n\r\n");
        assert_eq!(finish_chunk(Reason::Stop), "0\r\n\r\n");
        assert_eq!(finish_chunk(Reason::Failed), "0\r\n\r\n");
        assert_eq!(first_split(true, 2048, 4096), 4096);
        assert_eq!(first_split(true, 2048, 100), 100);
        assert_eq!(first_split(false, 2048, 4096), 0);
    }
}
