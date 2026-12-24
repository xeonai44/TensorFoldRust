//! The video model's own request and reply types, beside [`crate::image`].
//!
//! Port of `zig/src/core/video_api.zig` (118 lines). The Zig allocator/pointer
//! fields (`result: *VideoResult`, `clip: *ArrayList(u8)`, `alloc`) become owned
//! fields of [`VideoRequest`], and the `{ctx, publish}` observer becomes a trait
//! object borrowing the caller's state.

use crate::event::Reason;
use crate::image::LoraPick;

/// One rendered clip: byte count, frames that landed, and why the pass ended
/// (`.cancelled` counts them).
///
/// Upstream: `video_api.zig:5  pub const VideoResult`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VideoResult {
    pub bytes: usize,
    pub frames: u32,
    pub reason: Reason,
}

/// A request outside an engine's stated bounds, refused by [`VideoInfo::admit`] before
/// any work.
///
/// Upstream: `video_api.zig:8  pub const VideoError = error{ ... }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoError {
    Limits,
    Width,
    Height,
    FrameCount,
    Fps,
    PixelFrames,
    PromptTokens,
    NegativeTokens,
    Observer,
    Loras,
    ImageToVideo,
}

impl std::fmt::Display for VideoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VideoError::Limits => "Limits",
            VideoError::Width => "Width",
            VideoError::Height => "Height",
            VideoError::FrameCount => "FrameCount",
            VideoError::Fps => "Fps",
            VideoError::PixelFrames => "PixelFrames",
            VideoError::PromptTokens => "PromptTokens",
            VideoError::NegativeTokens => "NegativeTokens",
            VideoError::Observer => "Observer",
            VideoError::Loras => "Loras",
            VideoError::ImageToVideo => "ImageToVideo",
        })
    }
}

impl std::error::Error for VideoError {}

/// A submit's refusal from an engine's video entry.
///
/// Upstream: `engine_api.zig:86  pub const VideoSubmitError = error{ Closed, Busy, InvalidRequest, Unsupported };`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoSubmitError {
    Closed,
    Busy,
    InvalidRequest,
    Unsupported,
}

impl std::fmt::Display for VideoSubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            VideoSubmitError::Closed => "Closed",
            VideoSubmitError::Busy => "Busy",
            VideoSubmitError::InvalidRequest => "InvalidRequest",
            VideoSubmitError::Unsupported => "Unsupported",
        })
    }
}

impl std::error::Error for VideoSubmitError {}

/// What the engine's video host serves, fixed once it has loaded: the host's stated
/// limits.
///
/// Upstream: `video_api.zig:23  pub const VideoInfo`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoInfo {
    pub max_width: u16,
    pub max_height: u16,
    pub min_frames: u32,
    pub max_frames: u32,
    /// Admitted frame counts are `k * frame_stride + frame_offset` inside the min/max above.
    pub frame_stride: u32,
    pub frame_offset: u32,
    pub min_fps: f32,
    pub max_fps: f32,
    /// The largest width * height * frames one clip may hold.
    pub max_pixel_frames: u64,
    pub max_prompt_tokens: u32,
    /// The most tokens a request's negative prompt may hold; zero refuses every negative prompt.
    pub max_negative_tokens: u32,
    /// The engine calls `report` after each frame, so `observer` is served.
    pub progress: bool,
    /// The engine runs a request's `loras` as runtime overlays.
    pub loras: bool,
    /// The engine starts from `first_frame` when a request names one.
    pub image_to_video: bool,
}

impl VideoInfo {
    /// Whether these limits admit one frame count at 1x1 within the pixel-frame budget.
    ///
    /// Upstream: `video_api.zig:43  pub fn usable`.
    pub fn usable(&self) -> bool {
        if self.max_width == 0
            || self.max_height == 0
            || self.min_frames == 0
            || self.max_frames < self.min_frames
            || self.frame_stride == 0
            || self.frame_offset > self.max_frames
            || !self.min_fps.is_finite()
            || !self.max_fps.is_finite()
            || self.min_fps <= 0.0
            || self.max_fps < self.min_fps
            || self.max_pixel_frames == 0
        {
            return false;
        }
        let lo = self.min_frames.max(self.frame_offset);
        let rem = (lo - self.frame_offset) % self.frame_stride;
        let first = u64::from(lo) + u64::from((self.frame_stride - rem) % self.frame_stride);
        first <= u64::from(self.max_frames) && first <= self.max_pixel_frames
    }

    /// The bounds to advertise: only a serving engine with usable limits reports video.
    ///
    /// Upstream: `video_api.zig:55  pub fn advertised`.
    pub fn advertised(&self, served: bool) -> Option<VideoInfo> {
        if served && self.usable() {
            Some(*self)
        } else {
            None
        }
    }

    /// Refuse a request outside these bounds; `Limits` means the bounds themselves are
    /// unusable.
    ///
    /// Upstream: `video_api.zig:60  pub fn admit`.
    pub fn admit(&self, request: &VideoRequest<'_>) -> Result<(), VideoError> {
        if !self.usable() {
            return Err(VideoError::Limits);
        }
        if request.width == 0 || request.width > self.max_width {
            return Err(VideoError::Width);
        }
        if request.height == 0 || request.height > self.max_height {
            return Err(VideoError::Height);
        }
        if request.frames < self.min_frames || request.frames > self.max_frames {
            return Err(VideoError::FrameCount);
        }
        if request.frames < self.frame_offset
            || (request.frames - self.frame_offset) % self.frame_stride != 0
        {
            return Err(VideoError::FrameCount);
        }
        if !request.fps.is_finite() || request.fps < self.min_fps || request.fps > self.max_fps {
            return Err(VideoError::Fps);
        }
        let pixels =
            u128::from(request.width) * u128::from(request.height) * u128::from(request.frames);
        if pixels > u128::from(self.max_pixel_frames) {
            return Err(VideoError::PixelFrames);
        }
        if request.prompt.len() > self.max_prompt_tokens as usize {
            return Err(VideoError::PromptTokens);
        }
        if request.negative.len() > self.max_negative_tokens as usize {
            return Err(VideoError::NegativeTokens);
        }
        if let Some(observer) = request.observer.as_deref() {
            if !self.progress && !observer.cancel_only() {
                return Err(VideoError::Observer);
            }
        }
        if !request.loras.is_empty() && !self.loras {
            return Err(VideoError::Loras);
        }
        if request.first_frame.is_some() && !self.image_to_video {
            return Err(VideoError::ImageToVideo);
        }
        Ok(())
    }
}

/// Frames that have landed, reported once after each: `frames` of `total`, counting from
/// one.
///
/// Upstream: `video_api.zig:81  pub const VideoProgress`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VideoProgress {
    pub frames: u32,
    pub total: u32,
}

/// Called after frame `frames` lands; false cancels after it; it must not re-enter the
/// engine, and lives to `finished`.
///
/// Upstream: `video_api.zig:84  pub const VideoObserver = struct { ctx, publish,
/// cancel_only = false }`. The `ctx` pointer disappears; a boxed implementor borrows
/// whatever state its caller keeps beside the request.
pub trait VideoObserver {
    fn publish(&mut self, progress: VideoProgress) -> bool;

    /// A cancellation-only observer for an engine without progress: it never sees
    /// progress reports (upstream default false).
    fn cancel_only(&self) -> bool {
        false
    }
}

/// The one clip a request carries, caller-owned until `finished`.
///
/// Upstream: `video_api.zig:92  pub const VideoRequest`. The allocator disappears with
/// the Zig `ArrayList`: `clip` is an owned `Vec<u8>` here.
pub struct VideoRequest<'a> {
    pub prompt: &'a [u32],
    /// A negative prompt, bounded by `VideoInfo.max_negative_tokens` beside the positive one.
    pub negative: &'a [u32],
    pub width: u16,
    pub height: u16,
    pub frames: u32,
    pub fps: f32,
    pub seed: u64,
    pub result: VideoResult,
    /// The engine appends its one encoded clip here; the caller owns it when the request returns.
    pub clip: Vec<u8>,
    /// None keeps progress work off; the observer lives until the finished event.
    pub observer: Option<Box<dyn VideoObserver + 'a>>,
    /// The encoded first frame an image-to-video request starts from; None renders
    /// text to video.
    pub first_frame: Option<&'a [u8]>,
    /// Runtime LoRAs, in order; empty runs the checkpoint's weights alone.
    pub loras: &'a [LoraPick<'a>],
}

impl<'a> Default for VideoRequest<'a> {
    /// Mirrors the Zig field defaults (`negative = &.{}`, `observer = null`,
    /// `first_frame = null`, `loras = &.{}`), with zeroed required fields.
    fn default() -> Self {
        VideoRequest {
            prompt: &[],
            negative: &[],
            width: 0,
            height: 0,
            frames: 0,
            fps: 0.0,
            seed: 0,
            result: VideoResult::default(),
            clip: Vec::new(),
            observer: None,
            first_frame: None,
            loras: &[],
        }
    }
}

impl VideoRequest<'_> {
    /// Report that `completed` frames landed; false asks the engine to stop after this
    /// frame, cancelled.
    ///
    /// Upstream: `video_api.zig:114  pub fn report`.
    pub fn report(&mut self, completed: u32) -> bool {
        let total = self.frames;
        match self.observer.as_mut() {
            None => true,
            Some(observer) => observer.publish(VideoProgress {
                frames: completed,
                total,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Id;
    use crate::engine::{Engine, EventSink, Info, Memory, Status, SubmitError};
    use crate::event::{Event, Finished};
    use crate::request::Request;
    use std::sync::Mutex;

    /// The bytes a fake host appends, so the caller can tell its own buffer from an
    /// untouched one.
    const CLIP: &[u8] = b"CLIP";

    /// The bounds the tests start from: 1280x720, frames 1, 9, ..., 121 and 4..24 fps.
    const BOUNDS: VideoInfo = VideoInfo {
        max_width: 1280,
        max_height: 720,
        min_frames: 9,
        max_frames: 121,
        frame_stride: 8,
        frame_offset: 1,
        min_fps: 4.0,
        max_fps: 24.0,
        max_pixel_frames: 1280 * 720 * 121,
        max_prompt_tokens: 256,
        max_negative_tokens: 128,
        progress: true,
        loras: true,
        image_to_video: true,
    };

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
        frames: u32,
        fps: f32,
        seed: u64,
        observer: bool,
        first_frame: bool,
        loras: usize,
    }

    /// A request paused by `hold_after`, waiting for an outside cancel or `advance`.
    #[derive(Clone, Copy)]
    struct Held {
        id: Id,
        done: u32,
    }

    #[derive(Default)]
    struct State {
        seen: Seen,
        cancel_calls: usize,
        cancel_id: Option<Id>,
        active_id: Option<Id>,
        held: Option<Held>,
        cancelled: bool,
    }

    struct Stub {
        serve: bool,
        mode: Mode,
        limits: Option<VideoInfo>,
        /// Frames to render before returning in flight; zero renders the whole request at once.
        hold_after: u32,
        state: Mutex<State>,
    }

    impl Default for Stub {
        fn default() -> Self {
            Stub {
                serve: true,
                mode: Mode::Ok,
                limits: Some(BOUNDS),
                hold_after: 0,
                state: Mutex::new(State::default()),
            }
        }
    }

    impl Stub {
        /// Write the result and send `finished`; the request is no longer active.
        fn finish(
            &self,
            id: Id,
            request: &mut VideoRequest<'_>,
            sink: &mut dyn EventSink,
            frames: u32,
            reason: Reason,
        ) {
            request.result = VideoResult {
                bytes: if reason == Reason::Stop {
                    CLIP.len()
                } else {
                    0
                },
                frames,
                reason,
            };
            {
                let mut state = self.state.lock().unwrap();
                state.active_id = None;
                state.cancelled = false;
            }
            sink.event(
                id,
                Event::Finished(Finished {
                    reason,
                    ..Finished::default()
                }),
            );
        }

        /// Continue a request paused by `hold_after`, after a cancel that may have
        /// arrived meanwhile.
        fn advance(&self, request: &mut VideoRequest<'_>, sink: &mut dyn EventSink) {
            let Some(Held { id, done }) = self.state.lock().unwrap().held.take() else {
                return;
            };
            let mut done = done;
            if self.state.lock().unwrap().cancelled {
                self.finish(id, request, sink, done, Reason::Cancelled);
                return;
            }
            while done < request.frames {
                done += 1;
                let keep = request.report(done);
                let cancelled = self.state.lock().unwrap().cancelled;
                if !keep || cancelled {
                    self.finish(id, request, sink, done, Reason::Cancelled);
                    return;
                }
            }
            request.clip.extend_from_slice(CLIP);
            self.finish(id, request, sink, request.frames, Reason::Stop);
        }
    }

    impl Engine for Stub {
        fn info(&self) -> Info {
            Info {
                video: self.limits,
                ..Info::default()
            }
        }

        fn serves_video(&self) -> bool {
            self.serve
        }

        fn submit_video_hook(
            &self,
            id: Id,
            request: &mut VideoRequest<'_>,
            sink: &mut dyn EventSink,
        ) -> Result<(), VideoSubmitError> {
            {
                let mut state = self.state.lock().unwrap();
                let calls = state.seen.calls + 1;
                state.seen = Seen {
                    calls,
                    id,
                    prompt: request.prompt.to_vec(),
                    negative: request.negative.to_vec(),
                    width: request.width,
                    height: request.height,
                    frames: request.frames,
                    fps: request.fps,
                    seed: request.seed,
                    observer: request.observer.is_some(),
                    first_frame: request.first_frame.is_some(),
                    loras: request.loras.len(),
                };
            }
            match self.mode {
                Mode::Ok => {}
                Mode::Busy => return Err(VideoSubmitError::Busy),
                Mode::Invalid => return Err(VideoSubmitError::InvalidRequest),
            }
            {
                let mut state = self.state.lock().unwrap();
                state.active_id = Some(id);
                state.cancelled = false;
            }
            let mut done = 0u32;
            while done < request.frames {
                done += 1; // frame `done` lands before the observer hears about it
                let keep = request.report(done);
                let cancelled = self.state.lock().unwrap().cancelled;
                if !keep || cancelled {
                    self.finish(id, request, sink, done, Reason::Cancelled);
                    return Ok(());
                }
                if self.hold_after == done {
                    self.state.lock().unwrap().held = Some(Held { id, done });
                    return Ok(());
                }
            }
            request.clip.extend_from_slice(CLIP);
            self.finish(id, request, sink, request.frames, Reason::Stop);
            Ok(())
        }

        fn submit(
            &self,
            _id: Id,
            _request: Box<Request<'static>>,
            _sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            unreachable!()
        }

        fn cancel(&self, id: Id) {
            let mut state = self.state.lock().unwrap();
            state.cancel_calls += 1;
            state.cancel_id = Some(id);
            if state.active_id == Some(id) {
                state.cancelled = true;
            }
        }

        fn status(&self, _stream_tokens: &mut [u32]) -> Status {
            Status::default()
        }

        fn memory(&self, _reset_peak: bool) -> Option<Memory> {
            None
        }
    }

    /// The caller's end of the sink: one `finished` a clip, with the reason the engine
    /// stated.
    #[derive(Default)]
    struct Record {
        events: usize,
        id: Id,
        reason: Reason,
    }

    impl EventSink for Record {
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

    /// One caller-owned request: its prompt ids, its result, and its clip buffer.
    fn base_request<'a>(prompt: &'a [u32], negative: &'a [u32]) -> VideoRequest<'a> {
        VideoRequest {
            prompt,
            negative,
            width: 1280,
            height: 720,
            frames: 121,
            fps: 24.0,
            seed: 42,
            result: VideoResult::default(),
            clip: Vec::new(),
            observer: None,
            first_frame: None,
            loras: &[],
        }
    }

    /// An observer that keeps every frame running.
    struct Allow;

    impl VideoObserver for Allow {
        fn publish(&mut self, _progress: VideoProgress) -> bool {
            true
        }
    }

    /// A cancellation-only observer: admission accepts it on an engine without progress.
    struct CancelOnly;

    impl VideoObserver for CancelOnly {
        fn publish(&mut self, _progress: VideoProgress) -> bool {
            true
        }

        fn cancel_only(&self) -> bool {
            true
        }
    }

    /// Upstream: `video_api_test.zig:228  test "the video entry is reached with exactly
    /// the caller's fields"`.
    #[test]
    fn the_video_entry_is_reached_with_exactly_the_callers_fields() {
        let stub = Stub::default();
        let mut record = Record::default();
        let mut request = base_request(&PROMPT, &NEGATIVE);
        stub.submit_video(9, &mut request, &mut record)
            .expect("submitted");
        {
            let state = stub.state.lock().unwrap();
            let seen = &state.seen;
            assert_eq!(seen.calls, 1);
            assert_eq!(seen.id, 9);
            assert_eq!(seen.prompt.as_slice(), &[11, 12, 13]);
            assert_eq!(seen.negative.as_slice(), &[7, 8]);
            assert_eq!(seen.width, 1280);
            assert_eq!(seen.height, 720);
            assert_eq!(seen.frames, 121);
            assert_eq!(seen.fps, 24.0);
            assert_eq!(seen.seed, 42);
            assert!(!seen.observer);
            assert!(!seen.first_frame);
            assert_eq!(seen.loras, 0);
        }
        assert_eq!(request.clip.as_slice(), CLIP);
        assert_eq!(request.result.bytes, CLIP.len());
        assert_eq!(request.result.frames, 121);
        assert_eq!(request.result.reason, Reason::Stop);
        assert_eq!(record.events, 1);
        assert_eq!(record.reason, Reason::Stop);
    }

    /// Upstream: `video_api_test.zig:253  test "the limits admit each boundary and
    /// refuse one step past it"`.
    #[test]
    fn the_limits_admit_each_boundary_and_refuse_one_step_past_it() {
        let base_prompt = [11u32, 12, 13];
        let base_negative = [7u32, 8];
        let long = [0u32; 256];
        let longer = [0u32; 257];
        let neg = [0u32; 128];
        let neg_more = [0u32; 129];
        let picks = [LoraPick::new("style")];
        let mut request = base_request(&base_prompt, &base_negative);

        // 121 frames at 1280x720 is exactly the pixel-frame budget.
        assert_eq!(BOUNDS.admit(&request), Ok(()));

        request.frames = 9;
        assert_eq!(BOUNDS.admit(&request), Ok(()));
        request.frames = 8;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::FrameCount));
        request.frames = 122;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::FrameCount));
        request.frames = 10;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::FrameCount)); // inside min/max but between strides
        request.frames = 121;

        request.width = 0;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::Width));
        request.width = 1281;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::Width));
        request.width = 1280;

        request.height = 0;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::Height));
        request.height = 721;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::Height));
        request.height = 720;

        request.fps = 4.0;
        assert_eq!(BOUNDS.admit(&request), Ok(()));
        request.fps = 3.9;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::Fps));
        request.fps = 24.1;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::Fps));
        request.fps = 0.0;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::Fps));
        request.fps = f32::NAN;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::Fps));
        request.fps = f32::INFINITY;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::Fps));
        request.fps = 24.0;

        request.observer = Some(Box::new(Allow));
        assert_eq!(BOUNDS.admit(&request), Ok(()));
        let mut closed = BOUNDS;
        closed.progress = false;
        assert_eq!(closed.admit(&request), Err(VideoError::Observer));
        request.observer = Some(Box::new(CancelOnly));
        assert_eq!(closed.admit(&request), Ok(()));
        request.observer = None;

        request.loras = &picks;
        assert_eq!(BOUNDS.admit(&request), Ok(()));
        let mut no_loras = BOUNDS;
        no_loras.loras = false;
        assert_eq!(no_loras.admit(&request), Err(VideoError::Loras));
        request.loras = &[];

        request.first_frame = Some(&b"png"[..]);
        assert_eq!(BOUNDS.admit(&request), Ok(()));
        let mut text_only = BOUNDS;
        text_only.image_to_video = false;
        assert_eq!(text_only.admit(&request), Err(VideoError::ImageToVideo));
        request.first_frame = None;

        request.prompt = &long;
        assert_eq!(BOUNDS.admit(&request), Ok(()));
        request.prompt = &longer;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::PromptTokens));

        request.prompt = &long;
        request.negative = &neg;
        assert_eq!(BOUNDS.admit(&request), Ok(()));
        request.negative = &neg_more;
        assert_eq!(BOUNDS.admit(&request), Err(VideoError::NegativeTokens));
        request.negative = &[];

        let mut broken = BOUNDS;
        broken.frame_stride = 0;
        assert_eq!(broken.admit(&request), Err(VideoError::Limits));
        broken = BOUNDS;
        broken.frame_offset = 200;
        assert_eq!(broken.admit(&request), Err(VideoError::Limits));
        broken = BOUNDS;
        broken.min_fps = f32::NAN;
        assert_eq!(broken.admit(&request), Err(VideoError::Limits));

        broken = BOUNDS;
        broken.min_frames = 2;
        broken.max_frames = 2;
        broken.frame_stride = 2;
        broken.frame_offset = 1;
        assert!(!broken.usable());
        assert_eq!(broken.admit(&request), Err(VideoError::Limits));
    }

    /// Upstream: `video_api_test.zig:351  test "the pixel-frame budget counts width
    /// times height times frames and admits the last one"`.
    #[test]
    fn the_pixel_frame_budget_counts_width_times_height_times_frames_and_admits_the_last_one() {
        let small = VideoInfo {
            max_width: 64,
            max_height: 64,
            min_frames: 1,
            max_frames: 100,
            frame_stride: 1,
            frame_offset: 0,
            min_fps: 1.0,
            max_fps: 30.0,
            max_pixel_frames: 64 * 64 * 60,
            max_prompt_tokens: 16,
            max_negative_tokens: 16,
            progress: false,
            loras: false,
            image_to_video: false,
        };
        let mut request = base_request(&PROMPT, &NEGATIVE);
        request.width = 64;
        request.height = 64;
        request.frames = 60;
        request.fps = 30.0;
        assert_eq!(small.admit(&request), Ok(()));
        request.frames = 61;
        assert_eq!(small.admit(&request), Err(VideoError::PixelFrames));
    }

    /// Upstream: `video_api_test.zig:376  test "an engine without the video entry is
    /// unsupported and advertises nothing"`.
    #[test]
    fn an_engine_without_the_video_entry_is_unsupported_and_advertises_nothing() {
        let stub = Stub {
            serve: false,
            ..Stub::default()
        };
        let mut record = Record::default();
        let mut request = base_request(&PROMPT, &NEGATIVE);
        assert!(stub.advertised_info().video.is_none());
        assert!(Info::default().video.is_none());
        assert_eq!(
            stub.submit_video(1, &mut request, &mut record),
            Err(VideoSubmitError::Unsupported)
        );
        assert_eq!(stub.state.lock().unwrap().seen.calls, 0);
        assert!(request.clip.is_empty());
        assert_eq!(record.events, 0);
    }

    /// Upstream: `video_api_test.zig:391  test "an engine with the video entry
    /// advertises the limits it states"`.
    #[test]
    fn an_engine_with_the_video_entry_advertises_the_limits_it_states() {
        let stub = Stub::default();
        assert_eq!(stub.advertised_info().video, Some(BOUNDS));
    }

    /// Upstream: `video_api_test.zig:398  test "an engine error comes back to the
    /// caller unchanged"`.
    #[test]
    fn an_engine_error_comes_back_to_the_caller_unchanged() {
        for (mode, want) in [
            (Mode::Busy, VideoSubmitError::Busy),
            (Mode::Invalid, VideoSubmitError::InvalidRequest),
        ] {
            let stub = Stub {
                mode,
                ..Stub::default()
            };
            let mut record = Record::default();
            let mut request = base_request(&PROMPT, &NEGATIVE);
            assert_eq!(stub.submit_video(3, &mut request, &mut record), Err(want));
            assert!(request.clip.is_empty());
            assert_eq!(record.events, 0);
        }
    }

    /// Upstream: `video_api_test.zig:416  test "a request outside the limits is
    /// refused before the engine is reached"`.
    #[test]
    fn a_request_outside_the_limits_is_refused_before_the_engine_is_reached() {
        let stub = Stub::default();
        let mut record = Record::default();
        let neg = [0u32; 129];
        let mut request = base_request(&PROMPT, &NEGATIVE);
        request.width = 0;
        assert_eq!(
            stub.submit_video(1, &mut request, &mut record),
            Err(VideoSubmitError::InvalidRequest)
        );
        request.width = 1280;
        request.frames = 10;
        assert_eq!(
            stub.submit_video(1, &mut request, &mut record),
            Err(VideoSubmitError::InvalidRequest)
        );
        request.frames = 121;
        request.negative = &neg;
        assert_eq!(
            stub.submit_video(1, &mut request, &mut record),
            Err(VideoSubmitError::InvalidRequest)
        );
        request.negative = &[];
        assert_eq!(stub.state.lock().unwrap().seen.calls, 0);
        assert_eq!(record.events, 0);
    }

    /// An observer that remembers every progress report of a full run.
    #[derive(Default)]
    struct Trail {
        seen: [u32; 16],
        calls: u32,
        total: u32,
    }

    impl Trail {
        fn publish(&mut self, progress: VideoProgress) -> bool {
            if (self.calls as usize) < self.seen.len() {
                self.seen[self.calls as usize] = progress.frames;
            }
            self.calls += 1;
            self.total = progress.total;
            true
        }
    }

    struct TrailObserver<'a>(&'a mut Trail);

    impl VideoObserver for TrailObserver<'_> {
        fn publish(&mut self, progress: VideoProgress) -> bool {
            self.0.publish(progress)
        }
    }

    /// Upstream: `video_api_test.zig:451  test "progress counts landed frames once
    /// each, and a finished clip reports them all"`.
    #[test]
    fn progress_counts_landed_frames_once_each_and_a_finished_clip_reports_them_all() {
        let stub = Stub::default();
        let mut record = Record::default();
        let mut trail = Trail::default();
        let mut request = base_request(&PROMPT, &NEGATIVE);
        request.frames = 9;
        request.observer = Some(Box::new(TrailObserver(&mut trail)));
        stub.submit_video(4, &mut request, &mut record)
            .expect("submitted");
        assert_eq!(request.result.frames, 9);
        assert_eq!(request.result.reason, Reason::Stop);
        assert_eq!(request.clip.as_slice(), CLIP);
        assert_eq!(record.events, 1);
        drop(request);
        assert_eq!(trail.calls, 9);
        assert_eq!(trail.total, 9);
        for (i, got) in trail.seen[..9].iter().enumerate() {
            assert_eq!(*got, i as u32 + 1);
        }
    }

    /// An observer that stops after two landed frames and remembers the last progress it
    /// saw.
    #[derive(Default)]
    struct Watch {
        calls: u32,
        last: VideoProgress,
    }

    impl Watch {
        fn publish(&mut self, progress: VideoProgress) -> bool {
            self.calls += 1;
            self.last = progress;
            progress.frames < 2
        }
    }

    struct WatchObserver<'a>(&'a mut Watch);

    impl VideoObserver for WatchObserver<'_> {
        fn publish(&mut self, progress: VideoProgress) -> bool {
            self.0.publish(progress)
        }
    }

    /// Upstream: `video_api_test.zig:484  test "an observer's false ends after the
    /// frame that landed, cancelled"`.
    #[test]
    fn an_observers_false_ends_after_the_frame_that_landed_cancelled() {
        let stub = Stub::default();
        let mut record = Record::default();
        let mut watch = Watch::default();
        let mut request = base_request(&PROMPT, &NEGATIVE);
        request.observer = Some(Box::new(WatchObserver(&mut watch)));
        stub.submit_video(7, &mut request, &mut record)
            .expect("submitted");
        assert_eq!(request.result.frames, 2);
        assert_eq!(request.result.reason, Reason::Cancelled);
        assert!(request.clip.is_empty());
        assert_eq!(record.events, 1);
        assert_eq!(record.id, 7);
        assert_eq!(record.reason, Reason::Cancelled);
        drop(request);
        assert_eq!(watch.calls, 2);
        assert_eq!(watch.last.frames, 2);
        assert_eq!(watch.last.total, 121);
    }

    /// Upstream: `video_api_test.zig:504  test "Engine.cancel from outside stops the
    /// active request at its boundary"`.
    #[test]
    fn engine_cancel_from_outside_stops_the_active_request_at_its_boundary() {
        let stub = Stub {
            hold_after: 2,
            ..Stub::default()
        };
        let mut record = Record::default();
        let mut request = base_request(&PROMPT, &NEGATIVE);
        request.frames = 9;
        stub.submit_video(5, &mut request, &mut record)
            .expect("in flight");
        assert_eq!(record.events, 0); // still in flight
        stub.cancel(5);
        {
            let state = stub.state.lock().unwrap();
            assert_eq!(state.cancel_calls, 1);
            assert_eq!(state.cancel_id, Some(5));
        }
        stub.advance(&mut request, &mut record);
        assert_eq!(request.result.frames, 2);
        assert_eq!(request.result.reason, Reason::Cancelled);
        assert!(request.clip.is_empty());
        assert_eq!(record.events, 1);
        assert_eq!(record.reason, Reason::Cancelled);
    }

    /// Upstream: `video_api_test.zig:524  test "an unknown cancel id leaves the active
    /// request running"`.
    #[test]
    fn an_unknown_cancel_id_leaves_the_active_request_running() {
        let stub = Stub {
            hold_after: 2,
            ..Stub::default()
        };
        let mut record = Record::default();
        let mut request = base_request(&PROMPT, &NEGATIVE);
        request.frames = 9;
        stub.submit_video(5, &mut request, &mut record)
            .expect("in flight");
        stub.cancel(6);
        {
            let state = stub.state.lock().unwrap();
            assert_eq!(state.cancel_calls, 1);
            assert_eq!(state.cancel_id, Some(6));
        }
        stub.advance(&mut request, &mut record);
        assert_eq!(request.result.frames, 9);
        assert_eq!(request.result.reason, Reason::Stop);
        assert_eq!(request.clip.as_slice(), CLIP);
        assert_eq!(record.events, 1);
        assert_eq!(record.reason, Reason::Stop);
    }

    /// Upstream: `video_api_test.zig:544  test "unusable limits are not advertised and
    /// the video entry is unsupported"`.
    #[test]
    fn unusable_limits_are_not_advertised_and_the_video_entry_is_unsupported() {
        let mut bad = BOUNDS;
        bad.min_frames = 2;
        bad.max_frames = 2;
        bad.frame_stride = 2;
        bad.frame_offset = 1;
        assert!(!bad.usable());
        assert!(bad.advertised(false).is_none());
        assert!(bad.advertised(true).is_none());
        let mut usable = bad;
        usable.frame_offset = 0;
        assert!(usable.usable());
        assert!(usable.advertised(true).is_some());

        let stub = Stub {
            limits: Some(bad),
            ..Stub::default()
        };
        let mut record = Record::default();
        let mut request = base_request(&PROMPT, &NEGATIVE);
        assert!(stub.advertised_info().video.is_none());
        assert_eq!(
            stub.submit_video(1, &mut request, &mut record),
            Err(VideoSubmitError::Unsupported)
        );
        assert_eq!(stub.state.lock().unwrap().seen.calls, 0);
        assert_eq!(record.events, 0);
    }

    /// Upstream: `video_api_test.zig:570  test "a legal lattice whose first frame
    /// exceeds the pixel budget is unusable"`.
    #[test]
    fn a_legal_lattice_whose_first_frame_exceeds_the_pixel_budget_is_unusable() {
        let mut tight = BOUNDS;
        tight.min_frames = 2;
        tight.max_frames = 2;
        tight.frame_stride = 1;
        tight.frame_offset = 0;
        tight.max_pixel_frames = 2; // 1x1 at two frames fits exactly
        let mut request = base_request(&PROMPT, &NEGATIVE);
        request.width = 1;
        request.height = 1;
        request.frames = 2;
        assert!(tight.usable());
        assert_eq!(tight.admit(&request), Ok(()));
        tight.max_pixel_frames = 1; // the first legal frame no longer fits at 1x1
        assert!(!tight.usable());
        assert!(tight.advertised(true).is_none());
        assert_eq!(tight.admit(&request), Err(VideoError::Limits));

        let stub = Stub {
            limits: Some(tight),
            ..Stub::default()
        };
        let mut record = Record::default();
        assert!(stub.advertised_info().video.is_none());
        assert_eq!(
            stub.submit_video(1, &mut request, &mut record),
            Err(VideoSubmitError::Unsupported)
        );
        assert_eq!(stub.state.lock().unwrap().seen.calls, 0);
        assert_eq!(record.events, 0);
    }

    /// Port-added: the entry sees the observer, first frame and LoRA picks the
    /// caller attached, and a cancel-only observer is served without progress.
    #[test]
    fn the_video_entry_receives_observer_first_frame_and_loras() {
        let stub = Stub {
            limits: Some(VideoInfo {
                progress: false,
                ..BOUNDS
            }),
            ..Stub::default()
        };
        let mut record = Record::default();
        let picks = [LoraPick::new("style")];
        let mut request = base_request(&PROMPT, &NEGATIVE);
        request.observer = Some(Box::new(CancelOnly));
        request.first_frame = Some(&b"png"[..]);
        request.loras = &picks;
        stub.submit_video(5, &mut request, &mut record)
            .expect("submitted");
        {
            let state = stub.state.lock().unwrap();
            assert!(state.seen.observer);
            assert!(state.seen.first_frame);
            assert_eq!(state.seen.loras, 1);
        }
        assert_eq!(request.result.reason, Reason::Stop);
    }

    /// Port-added: the defaults match the Zig fields' declared defaults.
    #[test]
    fn the_video_field_defaults_match_upstream() {
        let result = VideoResult::default();
        assert_eq!(result.bytes, 0);
        assert_eq!(result.frames, 0);
        assert_eq!(result.reason, Reason::Stop);
        let info = VideoInfo {
            max_width: 16,
            max_height: 16,
            min_frames: 1,
            max_frames: 1,
            frame_stride: 1,
            frame_offset: 0,
            min_fps: 1.0,
            max_fps: 1.0,
            max_pixel_frames: 16 * 16,
            max_prompt_tokens: 1,
            max_negative_tokens: 0,
            progress: false,
            loras: false,
            image_to_video: false,
        };
        let previewless = VideoRequest {
            prompt: &[],
            negative: &[],
            width: 16,
            height: 16,
            frames: 1,
            fps: 1.0,
            seed: 0,
            result: VideoResult::default(),
            clip: Vec::new(),
            observer: None,
            first_frame: None,
            loras: &[],
        };
        assert!(!info.progress && !info.loras && !info.image_to_video);
        assert_eq!(info.admit(&previewless), Ok(()));
        // Defaulted fields on the request.
        let mut d = VideoRequest::default();
        assert!(d.negative.is_empty());
        assert!(d.observer.is_none());
        assert!(d.first_frame.is_none());
        assert!(d.loras.is_empty());
        assert!(d.report(1));
    }
}
