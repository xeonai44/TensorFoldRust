//! A speech engine's request, result and advertised limits.
//!
//! Port of `zig/src/core/speech_api.zig` (33 lines) and the speech-facing
//! declarations of `zig/src/core/engine_api.zig`. The Zig caller-owned slices
//! stay borrowed here; the mutable PCM buffer is borrowed for the request's
//! life, and the result is a field of [`SpeechRequest`] the way the other
//! media requests keep their result.

use crate::event::Reason;

/// Mono PCM written before a successful speech request's finished event;
/// `silence_mid`: speech ended in a long silence.
///
/// Upstream: `speech_api.zig:2  pub const SpeechResult`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeechResult {
    pub samples: usize,
    pub reason: Reason,
    pub silence_mid: bool,
}

/// A speech engine's audio format and limits (`Info.speech`).
///
/// Upstream: `speech_api.zig:28  pub const SpeechInfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeechInfo {
    pub sample_rate: u32,
    pub frame_length: u32,
    pub max_frames: u32,
    pub max_prompt_tokens: u32,
}

/// A submit's refusal from an engine's speech entry.
///
/// Upstream: `engine_api.zig:71  pub const SpeechSubmitError = error{ Closed,
/// Busy, InvalidRequest, Unsupported };`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeechSubmitError {
    Closed,
    Busy,
    InvalidRequest,
    Unsupported,
}

impl std::fmt::Display for SpeechSubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SpeechSubmitError::Closed => "Closed",
            SpeechSubmitError::Busy => "Busy",
            SpeechSubmitError::InvalidRequest => "InvalidRequest",
            SpeechSubmitError::Unsupported => "Unsupported",
        })
    }
}

impl std::error::Error for SpeechSubmitError {}

/// A speech engine's voice encoder refusals.
///
/// Upstream: `engine_api.zig:72  pub const EncodeVoiceError = error{ BadWav,
/// Closed, Failed, OutOfMemory };`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeVoiceError {
    BadWav,
    Closed,
    Failed,
    OutOfMemory,
}

impl std::fmt::Display for EncodeVoiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            EncodeVoiceError::BadWav => "BadWav",
            EncodeVoiceError::Closed => "Closed",
            EncodeVoiceError::Failed => "Failed",
            EncodeVoiceError::OutOfMemory => "OutOfMemory",
        })
    }
}

impl std::error::Error for EncodeVoiceError {}

/// Caller-owned until finished, even on cancellation; a streamed request's
/// `pcm[0..n]` is the caller's after `Event::Audio(n)`.
///
/// Upstream: `speech_api.zig:5  pub const SpeechRequest`. The Zig `result:
/// *SpeechResult` pointer becomes an owned field beside `pcm`, matching
/// [`crate::image::ImageRequest`]'s owned result and media buffers.
pub struct SpeechRequest<'a> {
    pub prompt: &'a [u32],
    pub frames: &'a [[i32; 11]],
    pub pcm: &'a mut [f32],
    pub result: SpeechResult,
    pub seed: u64,
    pub max_frames: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    /// Publishes decoded prefixes; whole replies also decode incrementally when
    /// a speech guard is enabled.
    pub stream: bool,
    /// End of the invariant reference prompt, excluding request text; 0
    /// disables reuse; backend saves no lookahead row.
    pub reference_rows: u32,
    /// Plain text frame rows for reference-conditioned semantic CFG; empty
    /// means no guidance.
    pub unconditioned: &'a [[i32; 11]],
    pub cfg_gamma: f32,
    /// A speaker embedding for the family's speaker row; empty: the prompt
    /// rows carry the voice, or there is none.
    pub speaker: &'a [f32],
    /// A reference clip to clone the voice from: mono samples at the family's
    /// rate; empty: none.
    pub reference_audio: &'a [f32],
}

impl<'a> Default for SpeechRequest<'a> {
    /// Mirrors the field defaults of `speech_api.zig:5`: `max_frames = 1024`,
    /// `temperature = 1`, `top_p = 0.9`, `top_k = 30`, `cfg_gamma = 1`.
    fn default() -> SpeechRequest<'a> {
        SpeechRequest {
            prompt: &[],
            frames: &[],
            pcm: &mut [],
            result: SpeechResult::default(),
            seed: 0,
            max_frames: 1024,
            temperature: 1.0,
            top_p: 0.9,
            top_k: 30,
            stream: false,
            reference_rows: 0,
            unconditioned: &[],
            cfg_gamma: 1.0,
            speaker: &[],
            reference_audio: &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_request_and_result_defaults_match_upstream() {
        let r = SpeechRequest::default();
        assert_eq!(r.max_frames, 1024);
        assert_eq!(r.temperature, 1.0);
        assert_eq!(r.top_p, 0.9);
        assert_eq!(r.top_k, 30);
        assert!(!r.stream);
        assert_eq!(r.reference_rows, 0);
        assert_eq!(r.cfg_gamma, 1.0);
        assert!(r.frames.is_empty() && r.unconditioned.is_empty());
        assert!(r.speaker.is_empty() && r.reference_audio.is_empty());
        assert!(r.pcm.is_empty());
        let result = SpeechResult::default();
        assert_eq!(result.samples, 0);
        assert_eq!(result.reason, Reason::Stop);
        assert!(!result.silence_mid);
        let info = SpeechInfo::default();
        assert_eq!(
            (info.sample_rate, info.frame_length, info.max_frames, info.max_prompt_tokens),
            (0, 0, 0, 0)
        );
    }
}

#[cfg(test)]
mod engine_tests {
    use super::*;
    use crate::engine::{Engine, EventSink, Info, Memory, Status};
    use crate::event::{Event, Finished};
    use crate::request::Request;
    use crate::Id;

    struct SpeechStub {
        serve: bool,
    }

    impl Engine for SpeechStub {
        fn info(&self) -> Info {
            Info {
                speech: self.serve.then_some(SpeechInfo {
                    sample_rate: 44_100,
                    frame_length: 4,
                    max_frames: 16,
                    max_prompt_tokens: 128,
                }),
                ..Info::default()
            }
        }

        fn serves_speech(&self) -> bool {
            self.serve
        }

        fn submit_speech_hook(
            &self,
            id: Id,
            request: &mut SpeechRequest<'_>,
            sink: &mut dyn EventSink,
        ) -> Result<(), SpeechSubmitError> {
            if !self.serve {
                return Err(SpeechSubmitError::Unsupported);
            }
            let pcm: [f32; 4] = [0.25, -0.25, 0.5, -0.5];
            request.pcm[..pcm.len()].copy_from_slice(&pcm);
            request.result = SpeechResult {
                samples: pcm.len(),
                reason: Reason::Stop,
                silence_mid: false,
            };
            sink.event(id, Event::Audio(pcm.len()));
            sink.event(
                id,
                Event::Finished(Finished {
                    reason: Reason::Stop,
                    ..Finished::default()
                }),
            );
            Ok(())
        }

        fn submit(
            &self,
            _id: Id,
            _request: Box<Request<'static>>,
            _sink: Box<dyn EventSink + Send>,
        ) -> Result<(), crate::engine::SubmitError> {
            unreachable!()
        }
        fn cancel(&self, _id: Id) {}
        fn status(&self, _stream_tokens: &mut [u32]) -> Status {
            Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<Memory> {
            None
        }
    }

    #[derive(Default)]
    struct Seen {
        audio: Vec<usize>,
        finished: usize,
    }

    impl EventSink for Seen {
        fn event(&mut self, _id: Id, event: Event<'_>) {
            match event {
                Event::Audio(n) => self.audio.push(n),
                Event::Finished(_) => self.finished += 1,
                _ => {}
            }
        }
    }

    #[test]
    fn speech_entry_updates_pcm_and_result_and_publishes_audio() {
        let stub = SpeechStub { serve: true };
        let mut pcm = [0f32; 16];
        let prompt = [1u32, 2, 3];
        let mut request = SpeechRequest {
            prompt: &prompt,
            pcm: &mut pcm,
            stream: true,
            ..SpeechRequest::default()
        };
        let mut seen = Seen::default();
        stub.submit_speech(7, &mut request, &mut seen)
            .expect("submitted");
        assert_eq!(request.result.samples, 4);
        assert_eq!(request.result.reason, Reason::Stop);
        assert_eq!(request.pcm[..4], [0.25, -0.25, 0.5, -0.5]);
        assert_eq!(seen.audio, [4]);
        assert_eq!(seen.finished, 1);
    }

    #[test]
    fn an_engine_without_the_speech_entry_is_unsupported_and_carries_no_limits() {
        let stub = SpeechStub { serve: false };
        let mut request = SpeechRequest::default();
        let mut seen = Seen::default();
        assert_eq!(
            stub.submit_speech(1, &mut request, &mut seen),
            Err(SpeechSubmitError::Unsupported)
        );
        assert_eq!(stub.encode_voice(b"wav"), Err(EncodeVoiceError::Failed));
        assert!(stub.info().speech.is_none());
        assert!(seen.audio.is_empty() && seen.finished == 0);
    }
}
