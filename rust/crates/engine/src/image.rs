//! The image model's own request and reply types.
//!
//! Port of `zig/src/core/image_api.zig` (67 lines). The Zig allocator/pointer
//! fields (`result: *ImageResult`, `png: *ArrayList(u8)`, `alloc`) become owned
//! fields of [`ImageRequest`], and the `{ctx, publish}` observer becomes a
//! trait object borrowing the caller's state.

use crate::event::Reason;

/// One picture: the encoded PNG's byte count and why the pass ended; the bytes are in
/// the request's `png`.
///
/// Upstream: `image_api.zig:5  pub const ImageResult`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageResult {
    pub bytes: usize,
    pub reason: Reason,
}

/// What the engine's image host serves, fixed once it has loaded: the host's stated
/// limits, each one non-zero.
///
/// Upstream: `image_api.zig:8  pub const ImageInfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageInfo {
    pub max_side: u16,
    pub max_pixels: u32,
    pub max_steps: u32,
    pub max_prompt_tokens: u32,
    /// The engine calls `report_step` after each step, so `stream` is served.
    pub progress: bool,
    /// The engine also passes a preview when `wants_preview`, so `preview_interval` is served.
    pub previews: bool,
    /// The engine runs a request's `loras` as runtime overlays, so the field is served.
    pub loras: bool,
}

/// A submit's refusal from an engine's image entry.
///
/// Upstream: `engine_api.zig:78  pub const ImageSubmitError = error{ Closed, Busy, InvalidRequest, Unsupported };`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageSubmitError {
    Closed,
    Busy,
    InvalidRequest,
    Unsupported,
}

impl std::fmt::Display for ImageSubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ImageSubmitError::Closed => "Closed",
            ImageSubmitError::Busy => "Busy",
            ImageSubmitError::InvalidRequest => "InvalidRequest",
            ImageSubmitError::Unsupported => "Unsupported",
        })
    }
}

impl std::error::Error for ImageSubmitError {}

/// One runtime LoRA a request names: an adapter in the engine's LoRA folder and the
/// strength it runs at.
///
/// Upstream: `image_api.zig:19  pub const LoraPick = struct { name, scale = 1 }`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoraPick<'a> {
    pub name: &'a str,
    pub scale: f32,
}

impl<'a> LoraPick<'a> {
    /// A pick at the default strength (1).
    pub fn new(name: &'a str) -> LoraPick<'a> {
        LoraPick { name, scale: 1.0 }
    }
}

impl Default for LoraPick<'_> {
    /// Mirrors the Zig default `scale = 1`.
    fn default() -> LoraPick<'static> {
        LoraPick {
            name: "",
            scale: 1.0,
        }
    }
}

/// A separate small PNG; borrowed only during the observer call, without changing the
/// final image's state.
///
/// Upstream: `image_api.zig:22  pub const ImagePreview`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePreview<'a> {
    pub png: &'a [u8],
    pub width: u16,
    pub height: u16,
}

impl<'a> ImagePreview<'a> {
    /// Upstream: `ImagePreview.max_side = 128`.
    pub const MAX_SIDE: u16 = 128;
    /// Upstream: `ImagePreview.max_bytes = 80 * 1024`.
    pub const MAX_BYTES: usize = 80 * 1024;
}

/// Called once after each completed denoising step; false asks the engine to finish
/// cancelled at this boundary.
///
/// Upstream: `image_api.zig:31  pub const ImageObserver = struct { ctx, publish,
/// preview_interval = 0 }`. The `ctx` pointer disappears; a boxed implementor borrows
/// whatever state its caller keeps beside the request.
pub trait ImageObserver {
    /// Publish after the step; a due preview is separate from the final PNG and valid
    /// until this call returns.
    fn publish(&mut self, step: u32, total: u32, preview: Option<ImagePreview<'_>>) -> bool;

    /// Steps between previews; 0 keeps preview and preview-work off (upstream default 0).
    fn preview_interval(&self) -> u32 {
        0
    }
}

/// The one picture a request carries, caller-owned until `finished`.
///
/// Upstream: `image_api.zig:38  pub const ImageRequest`. The allocator disappears with
/// the Zig `ArrayList`: `png` is an owned `Vec<u8>` here.
pub struct ImageRequest<'a> {
    pub prompt: &'a [u32],
    pub negative: &'a [u32],
    pub width: u16,
    pub height: u16,
    pub steps: u32,
    pub guidance: f32,
    pub seed: u64,
    pub result: ImageResult,
    /// The engine appends its one PNG here; the caller owns it when the request returns.
    pub png: Vec<u8>,
    /// None keeps progress and preview work off; the observer lives until the finished event.
    pub observer: Option<Box<dyn ImageObserver + 'a>>,
    /// Runtime LoRAs, in order; empty runs the checkpoint's weights alone.
    pub loras: &'a [LoraPick<'a>],
}

impl<'a> Default for ImageRequest<'a> {
    /// Mirrors the Zig field defaults (`negative = &.{}`, `observer = null`, `loras = &.{}`),
    /// with zeroed required fields.
    fn default() -> Self {
        ImageRequest {
            prompt: &[],
            negative: &[],
            width: 0,
            height: 0,
            steps: 0,
            guidance: 0.0,
            seed: 0,
            result: ImageResult::default(),
            png: Vec::new(),
            observer: None,
            loras: &[],
        }
    }
}

impl ImageRequest<'_> {
    /// Whether `report_step` for this step must carry a preview; false without an
    /// observer, so no preview is made.
    ///
    /// Upstream: `image_api.zig:57  pub fn wantsPreview`.
    pub fn wants_preview(&self, step: u32) -> bool {
        let Some(observer) = self.observer.as_deref() else {
            return false;
        };
        let interval = observer.preview_interval();
        interval > 0 && step > 0 && step <= self.steps && step % interval == 0
    }

    /// Publish after the step; a due preview is separate from the final PNG and valid
    /// until this call returns.
    ///
    /// Upstream: `image_api.zig:63  pub fn reportStep`.
    pub fn report_step(&mut self, step: u32, preview: Option<ImagePreview<'_>>) -> bool {
        let total = self.steps;
        match self.observer.as_mut() {
            None => true,
            Some(observer) => observer.publish(step, total, preview),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Id;
    use crate::engine::{Engine, Info, Status, SubmitError};
    use crate::event::{Event, Finished};
    use crate::request::Request;
    use std::sync::Mutex;

    /// The bytes a fake host appends: a PNG signature, so the caller can tell its own
    /// buffer from an untouched one.
    const PNG: &[u8] = b"\x89PNG\r\n\x1a\nIDAT";

    /// What a fake host's entry does when it is reached.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Mode {
        Ok,
        Busy,
        Invalid,
    }

    /// Every field the entry was handed, as the caller passed it.
    #[derive(Default)]
    struct Seen {
        calls: usize,
        id: Id,
        prompt: Vec<u32>,
        negative: Vec<u32>,
        width: u16,
        height: u16,
        steps: u32,
        guidance: f32,
        seed: u64,
    }

    struct Stub {
        serve: bool,
        mode: Mode,
        reason: Reason,
        limits: Option<ImageInfo>,
        state: Mutex<Seen>,
    }

    impl Default for Stub {
        fn default() -> Self {
            Stub {
                serve: true,
                mode: Mode::Ok,
                reason: Reason::Stop,
                limits: None,
                state: Mutex::new(Seen::default()),
            }
        }
    }

    impl Engine for Stub {
        fn info(&self) -> Info {
            Info {
                image: self.limits,
                ..Info::default()
            }
        }

        fn serves_image(&self) -> bool {
            self.serve
        }

        fn submit_image_hook(
            &self,
            id: Id,
            request: &mut ImageRequest<'_>,
            sink: &mut dyn crate::engine::EventSink,
        ) -> Result<(), ImageSubmitError> {
            {
                let mut seen = self.state.lock().unwrap();
                let calls = seen.calls + 1;
                *seen = Seen {
                    calls,
                    id,
                    prompt: request.prompt.to_vec(),
                    negative: request.negative.to_vec(),
                    width: request.width,
                    height: request.height,
                    steps: request.steps,
                    guidance: request.guidance,
                    seed: request.seed,
                };
            }
            match self.mode {
                Mode::Ok => {}
                Mode::Busy => return Err(ImageSubmitError::Busy),
                Mode::Invalid => return Err(ImageSubmitError::InvalidRequest),
            }
            request.png.extend_from_slice(PNG);
            request.result = ImageResult {
                bytes: PNG.len(),
                reason: self.reason,
            };
            sink.event(
                id,
                Event::Finished(Finished {
                    reason: self.reason,
                    ..Finished::default()
                }),
            );
            Ok(())
        }

        fn submit(
            &self,
            _id: Id,
            _request: Box<Request<'static>>,
            _sink: Box<dyn crate::engine::EventSink + Send>,
        ) -> Result<(), SubmitError> {
            unreachable!()
        }

        fn cancel(&self, _id: Id) {}

        fn status(&self, _stream_tokens: &mut [u32]) -> Status {
            Status::default()
        }

        fn memory(&self, _reset_peak: bool) -> Option<crate::engine::Memory> {
            None
        }
    }

    /// The caller's end of the sink: one `finished` a picture, with the reason the
    /// engine stated.
    #[derive(Default)]
    struct Record {
        events: usize,
        id: Id,
        reason: Reason,
    }

    impl crate::engine::EventSink for Record {
        fn event(&mut self, id: Id, event: Event<'_>) {
            if let Event::Finished(f) = event {
                self.events += 1;
                self.id = id;
                self.reason = f.reason;
            }
        }
    }

    const PROMPT: [u32; 3] = [11, 12, 13];
    const NEGATIVE: [u32; 2] = [7, 8];

    /// One caller-owned request: its prompt ids, its result, and its PNG buffer.
    fn base_request<'a>(prompt: &'a [u32], negative: &'a [u32]) -> ImageRequest<'a> {
        ImageRequest {
            prompt,
            negative,
            width: 1024,
            height: 768,
            steps: 8,
            guidance: 3.5,
            seed: 42,
            result: ImageResult::default(),
            png: Vec::new(),
            observer: None,
            loras: &[],
        }
    }

    /// Upstream: `image_api_test.zig:132  test "the image entry is reached with exactly
    /// the caller's fields"`.
    #[test]
    fn the_image_entry_is_reached_with_exactly_the_callers_fields() {
        let stub = Stub::default();
        let mut record = Record::default();
        let mut request = base_request(&PROMPT, &NEGATIVE);
        stub.submit_image(9, &mut request, &mut record)
            .expect("submitted");
        let seen = stub.state.lock().unwrap();
        assert_eq!(seen.calls, 1);
        assert_eq!(seen.id, 9);
        assert_eq!(seen.prompt.as_slice(), &[11, 12, 13]);
        assert_eq!(seen.negative.as_slice(), &[7, 8]);
        assert_eq!(seen.width, 1024);
        assert_eq!(seen.height, 768);
        assert_eq!(seen.steps, 8);
        assert_eq!(seen.guidance, 3.5);
        assert_eq!(seen.seed, 42);
    }

    /// Upstream: `image_api_test.zig:151  test "the PNG the engine appends is the
    /// caller's to free with its own allocator"` — ownership replaces the allocator.
    #[test]
    fn the_png_the_engine_appends_is_the_callers_own_buffer() {
        let stub = Stub::default();
        let mut record = Record::default();
        let mut request = base_request(&PROMPT, &NEGATIVE);
        stub.submit_image(1, &mut request, &mut record)
            .expect("submitted");
        assert_eq!(request.png.as_slice(), PNG);
        assert_eq!(request.result.bytes, PNG.len());
        assert_eq!(request.result.reason, Reason::Stop);
    }

    /// Upstream: `image_api_test.zig:164  test "an engine without the image entry is
    /// unsupported"`.
    #[test]
    fn an_engine_without_the_image_entry_is_unsupported() {
        let stub = Stub {
            serve: false,
            ..Stub::default()
        };
        let mut record = Record::default();
        let mut request = base_request(&PROMPT, &NEGATIVE);
        assert_eq!(
            stub.submit_image(1, &mut request, &mut record),
            Err(ImageSubmitError::Unsupported)
        );
        assert_eq!(stub.state.lock().unwrap().calls, 0);
        assert!(request.png.is_empty());
        assert_eq!(record.events, 0);
        assert!(stub.info().image.is_none());
    }

    /// Upstream: `image_api_test.zig:177  test "an engine error comes back to the
    /// caller unchanged"`.
    #[test]
    fn an_engine_error_comes_back_to_the_caller_unchanged() {
        for (mode, want) in [
            (Mode::Busy, ImageSubmitError::Busy),
            (Mode::Invalid, ImageSubmitError::InvalidRequest),
        ] {
            let stub = Stub {
                mode,
                ..Stub::default()
            };
            let mut record = Record::default();
            let mut request = base_request(&PROMPT, &NEGATIVE);
            assert_eq!(stub.submit_image(3, &mut request, &mut record), Err(want));
            assert!(request.png.is_empty());
            assert_eq!(record.events, 0);
        }
    }

    /// Upstream: `image_api_test.zig:195  test "Info carries the engine's image limits
    /// exactly, and none by default"`.
    #[test]
    fn info_carries_the_engines_image_limits_exactly_and_none_by_default() {
        let limits = ImageInfo {
            max_side: 2048,
            max_pixels: 4_194_304,
            max_steps: 50,
            max_prompt_tokens: 512,
            ..ImageInfo::default()
        };
        let stub = Stub {
            limits: Some(limits),
            ..Stub::default()
        };
        let info = stub.info();
        assert_eq!(info.image, Some(limits));
        assert_eq!(info.image.unwrap().max_side, 2048);
        assert_eq!(info.image.unwrap().max_pixels, 4_194_304);
        assert_eq!(info.image.unwrap().max_steps, 50);
        assert_eq!(info.image.unwrap().max_prompt_tokens, 512);
        assert!(Info::default().image.is_none());
    }

    /// Upstream: `image_api_test.zig:207  test "the finished event the engine sends
    /// arrives at the caller's sink"`.
    #[test]
    fn the_finished_event_the_engine_sends_arrives_at_the_callers_sink() {
        let stub = Stub {
            reason: Reason::Length,
            ..Stub::default()
        };
        let mut record = Record::default();
        let mut request = base_request(&PROMPT, &NEGATIVE);
        stub.submit_image(12, &mut request, &mut record)
            .expect("submitted");
        assert_eq!(record.events, 1);
        assert_eq!(record.id, 12);
        assert_eq!(record.reason, Reason::Length);
        assert_eq!(request.result.reason, Reason::Length);
    }

    /// Port-added: the upstream harness's `wantsPreview`/`reportStep` checks
    /// (`image_progress_test_harness.zig:89-91`), with a preview borrowed for the call.
    #[test]
    fn wants_preview_is_due_on_the_interval_and_report_step_borrows_the_preview() {
        const PREVIEW_PNG: &[u8] = b"tiny";

        struct Call {
            step: u32,
            total: u32,
            preview: Option<(Vec<u8>, u16, u16)>,
        }

        #[derive(Default)]
        struct Log {
            calls: Vec<Call>,
            keep: bool,
        }

        struct Observer<'a> {
            interval: u32,
            log: &'a mut Log,
        }

        impl ImageObserver for Observer<'_> {
            fn preview_interval(&self) -> u32 {
                self.interval
            }

            fn publish(
                &mut self,
                step: u32,
                total: u32,
                preview: Option<ImagePreview<'_>>,
            ) -> bool {
                self.log.calls.push(Call {
                    step,
                    total,
                    preview: preview.map(|p| (p.png.to_vec(), p.width, p.height)),
                });
                self.log.keep
            }
        }

        // Without an observer nothing is due and revision is accepted.
        let mut plain = base_request(&PROMPT, &NEGATIVE);
        assert!(!plain.wants_preview(2));
        assert!(plain.report_step(1, None));

        // A zero interval, step zero, past `steps`, and between intervals are not due.
        let mut log = Log {
            keep: true,
            ..Log::default()
        };
        let mut request = base_request(&PROMPT, &NEGATIVE);
        request.steps = 8;
        request.observer = Some(Box::new(Observer {
            interval: 2,
            log: &mut log,
        }));
        assert!(!request.wants_preview(0));
        assert!(!request.wants_preview(1));
        assert!(request.wants_preview(2));
        assert!(request.wants_preview(8));
        assert!(!request.wants_preview(9));

        let preview = ImagePreview {
            png: PREVIEW_PNG,
            width: 64,
            height: 48,
        };
        assert!(request.report_step(2, Some(preview)));
        assert!(request.report_step(4, None));
        let mut zero_log = Log::default();
        let mut zero = base_request(&PROMPT, &NEGATIVE);
        zero.observer = Some(Box::new(Observer {
            interval: 0,
            log: &mut zero_log,
        }));
        assert!(!zero.wants_preview(2));
        drop(zero);
        drop(request);

        assert_eq!(log.calls.len(), 2);
        assert_eq!(log.calls[0].step, 2);
        assert_eq!(log.calls[0].total, 8);
        assert_eq!(log.calls[0].preview, Some((PREVIEW_PNG.to_vec(), 64, 48)));
        assert_eq!(log.calls[1].step, 4);
        assert_eq!(log.calls[1].total, 8);
        assert!(log.calls[1].preview.is_none());

        // An observer's false asks the engine to finish cancelled at this boundary.
        let mut stop_log = Log {
            keep: false,
            ..Log::default()
        };
        let mut stopping = base_request(&PROMPT, &NEGATIVE);
        stopping.observer = Some(Box::new(Observer {
            interval: 1,
            log: &mut stop_log,
        }));
        assert!(!stopping.report_step(1, None));
        drop(stopping);
        assert_eq!(stop_log.calls.len(), 1);

        assert_eq!(ImagePreview::MAX_SIDE, 128);
        assert_eq!(ImagePreview::MAX_BYTES, 80 * 1024);
    }

    /// Port-added: `LoraPick`'s scale defaults to 1.
    #[test]
    fn lora_pick_scale_defaults_to_one() {
        assert_eq!(LoraPick::default().scale, 1.0);
        let pick = LoraPick {
            name: "style",
            ..LoraPick::default()
        };
        assert_eq!(pick.name, "style");
        assert_eq!(pick.scale, 1.0);
        assert_eq!(LoraPick::new("style").scale, 1.0);
    }
}
