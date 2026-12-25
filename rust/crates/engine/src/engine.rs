//! The engine a server drives, and what it reports about itself.
//!
//! Port of the `Info`, `PromptCachePlan`, `Status`, `Memory`, `Engine` and `Sink`
//! declarations of `zig/src/core/engine_api.zig`. The Zig vtable struct becomes a Rust
//! trait: the required slots stay required, and the optional slots (`keepalive`, `score`,
//! `learn`) become default methods returning "unsupported", so implementors grow into
//! them.

use crate::decision::Decision;
use crate::event::{Event, Reason};
use crate::image::{ImageInfo, ImageRequest, ImageSubmitError};
use crate::learn::{LearnError, LearnRequest, LearnSink};
use crate::ocr::Ocr;
use crate::request::Request;
use crate::speech::{EncodeVoiceError, SpeechRequest, SpeechSubmitError};
use crate::video::{VideoInfo, VideoRequest, VideoSubmitError};
use crate::vision::Vision;
use crate::Id;
use std::fmt;
use std::sync::Arc;

pub use crate::capabilities::Capability;

/// A reranker's label tokens: a prompt's relevance score is sigmoid(yes - no)
/// of their last-row logits.
///
/// Upstream: `engine_api.zig:119  pub const Rerank = struct { yes, no }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rerank {
    pub yes: u32,
    pub no: u32,
}

pub use crate::speech::SpeechInfo;

/// An opaque capability payload seam (`Info.embeddings` and `Info.readouts`)
/// until those lanes types are ported into this crate; capability readers ask
/// only whether it is present.
#[derive(Clone)]
pub struct Feature(Arc<dyn std::any::Any + Send + Sync>);

impl Feature {
    /// Wrap a payload the capability reader never inspects.
    pub fn new<T: std::any::Any + Send + Sync>(value: T) -> Feature {
        Feature(Arc::new(value))
    }

    /// The wrapped payload, for a consumer that knows its type.
    pub fn downcast_ref<T: std::any::Any>(&self) -> Option<&T> {
        self.0.downcast_ref()
    }
}

impl fmt::Debug for Feature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Feature(..)")
    }
}

/// What the engine serves, fixed once it has loaded.
///
/// Upstream: `engine_api.zig:118  pub const Info = struct { ... }`.
#[derive(Clone)]
pub struct Info {
    pub name: String,
    pub lanes: u32,
    pub text_generation: bool,
    /// Prompt plus reply tokens one request may use (0: no limit).
    pub context_window: u32,
    pub context_fitted: bool,
    /// What the engine enforces; the server refuses requests that need more.
    pub call_gates: bool,
    /// The engine observes loop_guard requests in its lane stream.
    pub loop_guard: bool,
    /// The engine enforces a token budget while the think block is open.
    pub thinking_budget: bool,
    /// The model can emit a reasoning block; false: all reply text is answer content.
    pub reasoning: bool,
    /// The reply opens its own think block or answers without one: text that does not open a
    /// block is all answer.
    pub reasoning_optional: bool,
    /// Server-set from the chat template: an explicit thinking off is honoured.
    pub thinking_switch: bool,
    /// Server-set from the tokenizer: the thinking close marker is one token.
    pub thinking_applicable: bool,
    /// The engine stops the reply after the think block at `think_budget` (every lane engine).
    pub answer_limit: bool,
    /// Accepted-path pocket activity is reported once per completed external request, with no
    /// extra forward.
    pub pocket_usage: bool,
    pub structures: bool,
    /// Requests may ask for `logprobs` (the engine's lanes give the target's rows).
    pub logprobs: bool,
    /// Requests' presence_penalty and frequency_penalty change the draws (false: nonzero is
    /// refused).
    pub penalties: bool,
    /// Requests may ask for `prompt_logprobs` (a prompt pass from 0 that reads every row).
    pub prompt_logprobs: bool,
    /// The engine keeps prompt states between requests, so `prefilled` counts the tokens
    /// it restored.
    pub prompt_cache: bool,
    /// Requests may carry cache_salt: their prompt cache key is apart per salt.
    pub cache_salt: bool,
    /// A prompt-only request (max_tokens 0) keeps its end state: the server prefills each
    /// reply for the next turn.
    pub warm_turns: bool,
    /// The engine decodes plain whatever a request asks: no drafter loaded, or this chip
    /// is faster plain.
    pub plain_only: bool,
    /// The engine scores decisions and writes no text: the server refuses text requests.
    pub decides: bool,
    /// Decisions may carry pictures.
    pub pictures: bool,
    /// The engine decodes greedily only: the server refuses a request with a temperature
    /// before admitting it.
    pub greedy_only: bool,
    /// The learner reads conversation prompts at any length through taps.
    pub slide_conversations: bool,
    /// Folded Memory Weights v3 is active for `--slide`.
    pub folded_memory: bool,
    /// The embedding surface, when the engine serves one. Upstream:
    /// `engine_api.zig:133  embeddings: ?lanes.embedding.Info = null`.
    pub embeddings: Option<Feature>,
    /// The readout surface, when the engine answers readout requests. Upstream:
    /// `engine_api.zig:134  readouts: ?lanes.readout.Info = null`.
    pub readouts: Option<Feature>,
    /// The speech surface, when the engine serves one. Upstream:
    /// `engine_api.zig:135  speech: ?SpeechInfo = null`.
    pub speech: Option<SpeechInfo>,
    /// The OCR reader, when the engine serves OCR pages. Upstream:
    /// `engine_api.zig:141  ocr: ?ocr.Ocr = null`.
    pub ocr: Option<Arc<dyn Ocr>>,
    /// The engine is a reranker (it scores decisions): upstream
    /// `engine_api.zig:202  rerank: ?Rerank = null`.
    pub rerank: Option<Rerank>,
    /// The engine serves one picture a request through `submit_image`; None: no image
    /// capability. Upstream: `engine_api.zig:137  image: ?ImageInfo = null`.
    pub image: Option<ImageInfo>,
    /// The engine serves one clip a request through `submit_video`; None: no video
    /// capability. Upstream: `engine_api.zig:139  video: ?VideoInfo = null`.
    pub video: Option<VideoInfo>,
    /// Image input (`--vision`); None: text only. Upstream:
    /// `engine_api.zig:206  vision: ?Vision = null`.
    pub vision: Option<Arc<dyn Vision>>,
    /// Prompt rows a prefill chunk at most, for the server's chunk starts (0: the engine
    /// cuts prompts itself).
    pub prefill_step: u32,
    /// A line the server prints once at startup (the engine's memory plan); empty: none.
    pub startup: String,
    /// The immutable retained-prefix plan applied at startup, not a process memory limit
    /// or current cache occupancy.
    pub prompt_cache_plan: Option<PromptCachePlan>,
}

impl fmt::Debug for Info {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let vision = self.vision.as_ref().map(|_| "<dyn Vision>");
        let ocr = self.ocr.as_ref().map(|_| "<dyn Ocr>");
        f.debug_struct("Info")
            .field("name", &self.name)
            .field("lanes", &self.lanes)
            .field("text_generation", &self.text_generation)
            .field("context_window", &self.context_window)
            .field("context_fitted", &self.context_fitted)
            .field("call_gates", &self.call_gates)
            .field("loop_guard", &self.loop_guard)
            .field("thinking_budget", &self.thinking_budget)
            .field("reasoning", &self.reasoning)
            .field("reasoning_optional", &self.reasoning_optional)
            .field("thinking_switch", &self.thinking_switch)
            .field("thinking_applicable", &self.thinking_applicable)
            .field("answer_limit", &self.answer_limit)
            .field("pocket_usage", &self.pocket_usage)
            .field("structures", &self.structures)
            .field("logprobs", &self.logprobs)
            .field("penalties", &self.penalties)
            .field("prompt_logprobs", &self.prompt_logprobs)
            .field("prompt_cache", &self.prompt_cache)
            .field("cache_salt", &self.cache_salt)
            .field("warm_turns", &self.warm_turns)
            .field("plain_only", &self.plain_only)
            .field("decides", &self.decides)
            .field("pictures", &self.pictures)
            .field("greedy_only", &self.greedy_only)
            .field("slide_conversations", &self.slide_conversations)
            .field("folded_memory", &self.folded_memory)
            .field("embeddings", &self.embeddings)
            .field("readouts", &self.readouts)
            .field("speech", &self.speech)
            .field("ocr", &ocr)
            .field("rerank", &self.rerank)
            .field("image", &self.image)
            .field("video", &self.video)
            .field("vision", &vision)
            .field("prefill_step", &self.prefill_step)
            .field("startup", &self.startup)
            .field("prompt_cache_plan", &self.prompt_cache_plan)
            .finish()
    }
}

impl Info {
    /// One loaded flag for both discovery and request checks; optional user features report
    /// presence.
    ///
    /// Upstream: `engine_api.zig:226  pub inline fn capability`.
    pub fn capability(&self, key: Capability) -> bool {
        crate::capabilities::read(self, key)
    }
}

impl Default for Info {
    /// Mirrors the Zig defaults at `engine_api.zig:118` (`lanes = 1`, `text_generation`,
    /// `thinking_budget` and `reasoning` true, the rest false, zeros and None).
    fn default() -> Self {
        Info {
            name: "lanes".to_string(),
            lanes: 1,
            text_generation: true,
            context_window: 0,
            context_fitted: false,
            call_gates: false,
            loop_guard: false,
            thinking_budget: true,
            reasoning: true,
            reasoning_optional: false,
            thinking_switch: false,
            thinking_applicable: false,
            answer_limit: false,
            pocket_usage: false,
            structures: false,
            logprobs: false,
            penalties: false,
            prompt_logprobs: false,
            prompt_cache: false,
            cache_salt: false,
            warm_turns: false,
            plain_only: false,
            decides: false,
            pictures: false,
            greedy_only: false,
            slide_conversations: false,
            folded_memory: false,
            embeddings: None,
            readouts: None,
            speech: None,
            ocr: None,
            rerank: None,
            image: None,
            video: None,
            vision: None,
            prefill_step: 0,
            startup: String::new(),
            prompt_cache_plan: None,
        }
    }
}

/// Upstream: `engine_api.zig:147  pub const PromptCachePlan = struct { ... }`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PromptCachePlan {
    pub source: PromptCacheSource,
    pub budget_bytes: u64,
    pub explicit_budget: bool,
    pub over_cap: Option<bool>,
    pub ram_bytes: Option<u64>,
    pub ready_footprint_bytes: Option<u64>,
    pub cap_bytes: Option<u64>,
    pub room_bytes: Option<u64>,
    pub margin_bytes: Option<u64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromptCacheSource {
    #[default]
    PhysicalFootprint,
    Explicit,
    MetalWorkingSet,
}

impl PromptCacheSource {
    /// The tag's name, the way `@tagName` prints it.
    pub fn source_name(&self) -> &'static str {
        match self {
            PromptCacheSource::PhysicalFootprint => "PhysicalFootprint",
            PromptCacheSource::Explicit => "Explicit",
            PromptCacheSource::MetalWorkingSet => "MetalWorkingSet",
        }
    }
}

/// Upstream: `engine_api.zig:194  pub const Memory = struct { ... }`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Memory {
    pub active: u64,
    pub cache: u64,
    pub peak: u64,
    pub pinned: u64,
}

/// Upstream: `engine_api.zig:208  pub const Status = struct { ... }`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Status {
    /// Requests in prefill or decode, and those waiting for a lane.
    pub running: u32,
    pub waiting: u32,
    pub decode_tokens_per_second: f64,
    pub prefill_tokens_per_second: f64,
    /// Requests that gave a lane up to a later one; None when the engine does not count
    /// them.
    pub preemptions: Option<u64>,
    pub warming: bool,
    /// Live streams written to the caller's buffer: tokens each holds.
    pub streams: usize,
    /// Generated tokens held by live streams, excluding their prompts.
    pub generation_tokens: u64,
}

/// Upstream: `engine_api.zig:223  pub const SubmitError = error{ Closed, Busy, MemoryPressure, InvalidSpans, InvalidRequest };`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitError {
    Closed,
    Busy,
    /// The host governs under critical memory pressure: the request is refused with 503.
    MemoryPressure,
    InvalidSpans,
    /// The engine refused the request's shape: a prompt-only request against a
    /// text engine (or the reverse), missing backend hooks, or both an
    /// embedding and a readout (`engine_api.zig:355`, `lane_prompt_only.zig:5`).
    InvalidRequest,
}

/// Where a request's events go.
///
/// Upstream: `engine_api.zig:112  pub const Sink = struct { ctx, event }` — ported
/// as a boxed trait object the host owns until the finished event. The upstream
/// comment carries over verbatim as the contract: "Called on the engine's thread:
/// it must return at once and not re-enter the engine."
pub trait EventSink: Send {
    fn event(&mut self, id: Id, event: Event<'_>);
}

// Upstream: `engine_api.zig:198  pub const Explain` (a backend's words for its own
// refusals) — folded into this port as the `String` an `Engine::submit`/`open` failure
// carries; a dedicated hook returns with the first real backend (Phase 1).

/// The engine a server drives.
///
/// Upstream: `engine_api.zig:268  pub const Engine = struct { ctx, vtable }`. Required
/// slots: `info`, `submit`, `cancel`, `status`, `memory`. Optional slots, ported as
/// default methods: `keepalive` (Metal-only idle target; returns None until the Metal
/// backend arrives — upstream `engine_api.zig:281`), `score` (`engine_api.zig:283`) and
/// `learn` (`engine_api.zig:285`).
pub trait Engine: Send + Sync {
    fn info(&self) -> Info;

    /// `submit` takes ownership of the request and its sink: upstream's contract
    /// keeps both alive "until its `finished` event" (engine_api.zig:45), which
    /// the port expresses by moving them in — the engine thread holds them until
    /// the finished event has gone out, then drops them (ADR-016).
    fn submit(
        &self,
        id: Id,
        request: Box<Request<'static>>,
        sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError>;

    /// Ends a request between rounds; its `finished` (cancelled) still arrives. Unknown
    /// ids are ignored.
    fn cancel(&self, id: Id);

    /// Live status; `stream_tokens` receives each live stream's token count.
    fn status(&self, stream_tokens: &mut [u32]) -> Status;

    /// Device memory in bytes, the peak since the last reset; None when the backend keeps
    /// no count.
    fn memory(&self, reset_peak: bool) -> Option<Memory>;

    /// The engine's queue as an idle keepalive target: the tick closure
    /// the server's ticker runs (one tiny commit that keeps macOS's
    /// residency wired); None when the backend has no queue target
    /// (upstream engine_api.zig:281's `keepalive` slot, Metal-only).
    fn keepalive(&self) -> Option<std::sync::Arc<dyn Fn() + Send + Sync>> {
        None
    }

    /// One logit per label, and the vocabulary logsumexp when `mass`; Unsupported
    /// until a family scores decisions.
    ///
    /// Upstream: `engine_api.zig:283  vtable.score`.
    fn score(
        &self,
        _prompt: &[u32],
        _labels: &[u32],
        _logits: &mut [f64],
        _mass: bool,
    ) -> Result<f64, ScoreError> {
        Err(ScoreError::Unsupported)
    }

    /// Each branch's label logits at its last row after the shared trunk; a
    /// refused decision names its reason in `d.problem`.
    ///
    /// Upstream: `engine_api.zig:285  vtable.decide`.
    fn decide(&self, _d: &mut Decision<'_>) -> Result<(), DecideError> {
        Err(DecideError::Unsupported)
    }

    /// Queue `request` for the family's learner; stays valid until `done`.
    fn learn(&self, _request: &LearnRequest, _sink: &mut dyn LearnSink) -> Result<(), LearnError> {
        Err(LearnError::Unsupported)
    }

    /// Whether this engine provides the image entry (`submit_image_hook`); upstream's
    /// `vtable.submit_image != null`. Default false.
    fn serves_image(&self) -> bool {
        false
    }

    /// The image hook; `Unsupported` when the engine serves no picture.
    ///
    /// Upstream: `engine_api.zig:312  vtable.submit_image` (the optional slot).
    fn submit_image_hook(
        &self,
        _id: Id,
        _request: &mut ImageRequest<'_>,
        _sink: &mut dyn EventSink,
    ) -> Result<(), ImageSubmitError> {
        Err(ImageSubmitError::Unsupported)
    }

    /// The image entry, or `Unsupported` when this engine serves no picture.
    ///
    /// Upstream: `engine_api.zig:372  pub fn submitImage`.
    fn submit_image(
        &self,
        id: Id,
        request: &mut ImageRequest<'_>,
        sink: &mut dyn EventSink,
    ) -> Result<(), ImageSubmitError> {
        if !self.serves_image() {
            return Err(ImageSubmitError::Unsupported);
        }
        self.submit_image_hook(id, request, sink)
    }

    /// Whether this engine provides the video entry (`submit_video_hook`); upstream's
    /// `vtable.submit_video != null`. Default false.
    fn serves_video(&self) -> bool {
        false
    }

    /// The video hook; `Unsupported` when the engine serves no video.
    ///
    /// Upstream: `engine_api.zig:314  vtable.submit_video` (the optional slot).
    fn submit_video_hook(
        &self,
        _id: Id,
        _request: &mut VideoRequest<'_>,
        _sink: &mut dyn EventSink,
    ) -> Result<(), VideoSubmitError> {
        Err(VideoSubmitError::Unsupported)
    }

    /// The video hook with the engine's stated bounds enforced, or `Unsupported` when it
    /// serves no usable video.
    ///
    /// Upstream: `engine_api.zig:377  pub fn submitVideo`.
    fn submit_video(
        &self,
        id: Id,
        request: &mut VideoRequest<'_>,
        sink: &mut dyn EventSink,
    ) -> Result<(), VideoSubmitError> {
        if !self.serves_video() {
            return Err(VideoSubmitError::Unsupported);
        }
        let bounds = self
            .advertised_info()
            .video
            .ok_or(VideoSubmitError::Unsupported)?;
        bounds
            .admit(request)
            .map_err(|_| VideoSubmitError::InvalidRequest)?;
        self.submit_video_hook(id, request, sink)
    }

    /// Whether this engine provides the speech entry (`submit_speech_hook`);
    /// upstream's `vtable.submit_speech != null`. Default false.
    fn serves_speech(&self) -> bool {
        false
    }

    /// The speech hook; `Unsupported` when the engine serves no speech.
    ///
    /// Upstream: `engine_api.zig:311  vtable.submit_speech` (the optional slot).
    fn submit_speech_hook(
        &self,
        _id: Id,
        _request: &mut SpeechRequest<'_>,
        _sink: &mut dyn EventSink,
    ) -> Result<(), SpeechSubmitError> {
        Err(SpeechSubmitError::Unsupported)
    }

    /// A speech request, or `Unsupported` when this engine serves no speech.
    /// The request's borrowed slices, PCM buffer and result stay caller-owned
    /// for the call; the engine reports decoded audio with `Event::Audio` and
    /// ends with `Event::Finished`, updating `request.result`.
    ///
    /// Upstream: `engine_api.zig:367  pub fn submitSpeech`.
    fn submit_speech(
        &self,
        id: Id,
        request: &mut SpeechRequest<'_>,
        sink: &mut dyn EventSink,
    ) -> Result<(), SpeechSubmitError> {
        self.submit_speech_hook(id, request, sink)
    }

    /// A reference WAV file's codec rows, on the speech engine's thread;
    /// `Failed` when the engine encodes no voices.
    ///
    /// Upstream: `engine_api.zig:319  vtable.encode_voice`.
    fn encode_voice(&self, _wav: &[u8]) -> Result<Vec<[i32; 10]>, EncodeVoiceError> {
        Err(EncodeVoiceError::Failed)
    }

    /// `info()` as the server sees it: a video advertisement is real only for a serving
    /// engine with usable bounds.
    ///
    /// Upstream: `engine_api.zig:345  pub fn info` (the filter on `out.video`).
    fn advertised_info(&self) -> Info {
        let mut out = self.info();
        if let Some(video) = out.video {
            out.video = video.advertised(self.serves_video());
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreError {
    Failed,
    Unsupported,
}

/// Why a decision did not complete.
///
/// Upstream: `engine_api.zig:283`'s `error{Failed, Refused}` apart from
/// `Unsupported` when the engine has no decide slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecideError {
    Failed,
    Refused,
    Unsupported,
}

/// A request-reason helper mirroring `Reason::from` uses upstream servers make; kept
/// here so translations share one spelling.
impl Reason {
    pub fn as_str(self) -> &'static str {
        match self {
            Reason::Stop => "stop",
            Reason::Length => "length",
            Reason::Cancelled => "cancelled",
            Reason::Failed => "failed",
            Reason::Silence => "silence",
        }
    }
}
