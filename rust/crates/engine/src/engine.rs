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
use crate::vision::{AudioOffer, Vision};
use crate::Id;
use std::fmt;
use std::sync::Arc;

pub use crate::capabilities::Capability;

/// The draft KV's element type.
///
/// Upstream: `lanes/config.zig:12  dtype: enum { bf16, f16, fp8, fp8_bf16 }`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvDtype {
    #[default]
    Bf16,
    F16,
    Fp8,
    Fp8Bf16,
}

impl KvDtype {
    /// The tag name, as Zig's `@tagName` prints it.
    pub fn name(self) -> &'static str {
        match self {
            KvDtype::Bf16 => "bf16",
            KvDtype::F16 => "f16",
            KvDtype::Fp8 => "fp8",
            KvDtype::Fp8Bf16 => "fp8_bf16",
        }
    }

    /// Parse the public tag name, else None.
    pub fn parse(name: &str) -> Option<KvDtype> {
        match name {
            "bf16" => Some(KvDtype::Bf16),
            "f16" => Some(KvDtype::F16),
            "fp8" => Some(KvDtype::Fp8),
            "fp8_bf16" => Some(KvDtype::Fp8Bf16),
            _ => None,
        }
    }
}

/// Which streams share a draft KV.
///
/// Upstream: `lanes/config.zig:13  scope: enum { stream, stream_limit, rank } = .stream`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvScope {
    #[default]
    Stream,
    StreamLimit,
    Rank,
}

impl KvScope {
    pub fn name(self) -> &'static str {
        match self {
            KvScope::Stream => "stream",
            KvScope::StreamLimit => "stream_limit",
            KvScope::Rank => "rank",
        }
    }

    pub fn parse(name: &str) -> Option<KvScope> {
        match name {
            "stream" => Some(KvScope::Stream),
            "stream_limit" => Some(KvScope::StreamLimit),
            "rank" => Some(KvScope::Rank),
            _ => None,
        }
    }
}

/// A draft KV's size, dtype and sharing scope.
///
/// Upstream: `engine_api.zig:122  pub const DraftKv = lanes.config.DraftKv`
/// (`lanes/config.zig:10`). The lanes crate keeps the copy its config uses;
/// this contract copy mirrors its fields for [`Info::draft_kv`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftKv {
    pub bytes: u64,
    pub dtype: KvDtype,
    pub scope: KvScope,
}

/// A named external drafter.
///
/// Upstream: `draft_sources.zig:10  pub const Named = struct { kind, name = "" }`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftNamed {
    pub kind: String,
    pub name: String,
}

/// Descriptive draft provenance; lane availability comes from the config the
/// round loop reads.
///
/// Upstream: `draft_sources.zig:5  pub const Sources`, re-exported at
/// `engine_api.zig:9` as `DraftSources`. The lanes crate owns `Sources` for
/// its stream config; this contract copy backs [`Info::draft_sources`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftSources {
    pub copies: bool,
    pub mtp: bool,
    pub drafter: Option<DraftNamed>,
}

/// The startup cache budget and least state.
///
/// Upstream: `engine_cache_plan.zig:2  PromptCacheCapacity`, re-exported at
/// `engine_api.zig:242`. Mirrors the core copy for [`Info::prompt_cache_capacity`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptCacheCapacity {
    pub budget_bytes: u64,
    pub minimum_state_bytes: u64,
}

/// Frozen CUDA pool sizing inputs: free bytes sampled at different phases.
///
/// Upstream: `cuda_pool_sizing.zig:4  pub const CudaPoolSizing`, re-exported at
/// `engine_api.zig:120`. Mirrors the core copy for [`Info::cuda_pool_after_warmup`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaPoolSizing {
    pub estimated_free_bytes: u64,
    pub measured_free_bytes: u64,
    pub final_free_bytes: u64,
    pub reserve_bytes: u64,
    pub growth_room_bytes: u64,
    pub estimated_pages: u64,
    pub measured_pages: u64,
    pub page_bytes: u64,
    pub page_tokens: u32,
}

/// Where grammar requests keep prompt states.
///
/// Upstream: `engine_api.zig:188  structured_states: enum { shared, own } = .shared`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StructuredStates {
    #[default]
    Shared,
    Own,
}

impl StructuredStates {
    /// The tag name, as Zig's `@tagName` prints it.
    pub fn name(self) -> &'static str {
        match self {
            StructuredStates::Shared => "shared",
            StructuredStates::Own => "own",
        }
    }

    /// Parse the public tag name, else None.
    pub fn parse(name: &str) -> Option<StructuredStates> {
        match name {
            "shared" => Some(StructuredStates::Shared),
            "own" => Some(StructuredStates::Own),
            _ => None,
        }
    }
}

/// A backend's words for its own refusals (a request it cannot serve); None:
/// the error's name.
///
/// Upstream: `engine_api.zig:265  pub const Explain = struct { ctx = null, text }`.
/// The Zig `anyerror` becomes a `'static` error object; the callback is a safe
/// function pointer over the optional context pointer, and dereferencing the
/// context remains the callback's responsibility.
pub struct Explain {
    pub ctx: Option<*mut std::ffi::c_void>,
    pub text: fn(Option<*mut std::ffi::c_void>, &(dyn std::error::Error + 'static)) -> Option<String>,
}

impl Explain {
    /// The backend's words for `err`, if it has any.
    pub fn words(&self, err: &(dyn std::error::Error + 'static)) -> Option<String> {
        (self.text)(self.ctx, err)
    }
}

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
    /// Draft KV the engine's drafter loaded, when one is served.
    pub draft_kv: Option<DraftKv>,
    /// The loaded world; multi-rank engines override the local engine's one before publication.
    pub benchmark_ranks: Option<u32>,
    /// Frozen public startup inventory, owned by the engine; never invokes an HTTP-thread collective.
    pub benchmark_group: Option<String>,
    pub name: String,
    pub lanes: u32,
    pub text_generation: bool,
    /// Prompt plus reply tokens one request may use (0: no limit).
    pub context_window: u32,
    /// Discovery-only limit for an engine that keeps its existing prefill admission and error policy.
    pub reported_context_window: Option<u32>,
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
    /// Prompt rows a prefill chunk at most, for the server's chunk starts (0:
    /// the engine cuts prompts itself).
    pub prefill_step: u32,
    /// The minimum distance between template message cuts; exact-start families
    /// may keep adjacent turns.
    pub prefill_min_chunk: u32,
    /// The engine keeps prompt states between requests, so `prefilled` counts the tokens
    /// it restored.
    pub prompt_cache: bool,
    /// Requests may carry cache_salt: their prompt cache key is apart per salt.
    pub cache_salt: bool,
    /// Startup cache budget and the smallest state admitted by the family's
    /// existing keep plan.
    pub prompt_cache_capacity: Option<PromptCacheCapacity>,
    /// The policy the engine runs under, one line (`/health` shows it); empty: none.
    pub policy: String,
    /// Frozen CUDA pool sizing inputs; the device report reads these without
    /// entering a device context.
    pub cuda_pool_after_warmup: Option<CudaPoolSizing>,
    /// A prompt-only request (max_tokens 0) keeps its end state: the server prefills each
    /// reply for the next turn.
    pub warm_turns: bool,
    /// Where grammar requests keep prompt states: shared, or their own (the server
    /// then skips their warm passes).
    pub structured_states: StructuredStates,
    /// The engine decodes plain whatever a request asks: no drafter loaded, or this chip
    /// is faster plain.
    pub plain_only: bool,
    /// Available proposals, independent of a request's choice to use them.
    pub draft_sources: DraftSources,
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
    /// Audio input (a speech model's encoder); None: none. Upstream:
    /// `engine_api.zig:208  audio: ?AudioOffer = null`.
    pub audio: Option<AudioOffer<'static>>,
    /// The immutable retained-prefix plan applied at startup, not a process memory limit
    /// or current cache occupancy.
    pub prompt_cache_plan: Option<PromptCachePlan>,
    /// `--decode-share`: the reply's share of a fill step's wall time beside live
    /// decoders; None: the engine's default.
    pub decode_share: Option<f64>,
    /// Engine-level default for `--decode-share`: long fills only; the flag wins; the
    /// env beats it; others pass None.
    pub default_decode_share: Option<f64>,
    /// A line the server prints once at startup (the engine's memory plan); empty: none.
    pub startup: String,
    /// Whether a request's caches fit beside the running streams' now (None: a free
    /// lane does); else it waits in order. Opaque seam for the core `Admit` trait.
    pub admit: Option<Feature>,
    /// A byte budget each request promises its caches from as it is admitted (None:
    /// none); never beside `admit`. Opaque seam for the core `Ledger` trait.
    pub ledger: Option<Feature>,
    /// `--execution-witness`: this engine's attestation of its supported path (None:
    /// unsupported). Opaque seam for the core `execution_witness::Source` trait.
    pub witness: Option<Feature>,
}

impl fmt::Debug for Info {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let vision = self.vision.as_ref().map(|_| "<dyn Vision>");
        let ocr = self.ocr.as_ref().map(|_| "<dyn Ocr>");
        let audio = self.audio.as_ref().map(|_| "<AudioOffer>");
        let admit = self.admit.as_ref().map(|_| "<Admit>");
        let ledger = self.ledger.as_ref().map(|_| "<Ledger>");
        let witness = self.witness.as_ref().map(|_| "<Witness>");
        f.debug_struct("Info")
            .field("draft_kv", &self.draft_kv)
            .field("benchmark_ranks", &self.benchmark_ranks)
            .field("benchmark_group", &self.benchmark_group)
            .field("name", &self.name)
            .field("lanes", &self.lanes)
            .field("text_generation", &self.text_generation)
            .field("context_window", &self.context_window)
            .field("reported_context_window", &self.reported_context_window)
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
            .field("prefill_step", &self.prefill_step)
            .field("prefill_min_chunk", &self.prefill_min_chunk)
            .field("prompt_cache", &self.prompt_cache)
            .field("cache_salt", &self.cache_salt)
            .field("prompt_cache_capacity", &self.prompt_cache_capacity)
            .field("policy", &self.policy)
            .field("cuda_pool_after_warmup", &self.cuda_pool_after_warmup)
            .field("warm_turns", &self.warm_turns)
            .field("structured_states", &self.structured_states)
            .field("plain_only", &self.plain_only)
            .field("draft_sources", &self.draft_sources)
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
            .field("audio", &audio)
            .field("prompt_cache_plan", &self.prompt_cache_plan)
            .field("decode_share", &self.decode_share)
            .field("default_decode_share", &self.default_decode_share)
            .field("startup", &self.startup)
            .field("admit", &admit)
            .field("ledger", &ledger)
            .field("witness", &witness)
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

    /// What a lane engine's streams enforce themselves (core/lanes/stream.zig):
    /// loop guards and answer limits.
    ///
    /// Upstream: `engine_api.zig:231  pub fn ofLanes`.
    pub fn of_lanes(mut self) -> Info {
        self.loop_guard = true;
        self.answer_limit = true;
        self
    }
}

impl Default for Info {
    /// Mirrors the Zig defaults at `engine_api.zig:118` (`lanes = 1`,
    /// `benchmark_ranks = Some(1)`, `prefill_min_chunk = 256`,
    /// `text_generation`, `thinking_budget` and `reasoning` true, the rest
    /// false, zeros and None).
    fn default() -> Self {
        Info {
            draft_kv: None,
            benchmark_ranks: Some(1),
            benchmark_group: None,
            name: "lanes".to_string(),
            lanes: 1,
            text_generation: true,
            context_window: 0,
            reported_context_window: None,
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
            prefill_step: 0,
            prefill_min_chunk: 256,
            prompt_cache: false,
            cache_salt: false,
            prompt_cache_capacity: None,
            policy: String::new(),
            cuda_pool_after_warmup: None,
            warm_turns: false,
            structured_states: StructuredStates::Shared,
            plain_only: false,
            draft_sources: DraftSources::default(),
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
            audio: None,
            prompt_cache_plan: None,
            decode_share: None,
            default_decode_share: None,
            startup: String::new(),
            admit: None,
            ledger: None,
            witness: None,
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

/// Upstream: `engine_api.zig:194  pub const Memory = struct { ... }` (the
/// `engine_status.zig:21  Memory` record).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub active: u64,
    pub cache: u64,
    pub peak: u64,
    pub pinned: u64,
    pub limit: Option<u64>,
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
    /// Filling prompts' total tokens and those still to prefill (None: no
    /// prompt is going in). Upstream `engine_status.zig:52`.
    pub fill_prompt_tokens: Option<u32>,
    pub fill_tokens_left: Option<u32>,
    /// A prompt pass is running whose backend reports no fill progress: the
    /// totals stay None rather than guessed.
    pub fill_unknown: bool,
    /// Changes whenever the filling set does. Upstream `engine_status.zig:57`.
    pub fill_run: u64,
}

/// Upstream: `engine_api.zig:273  pub const SubmitError = error{ Closed, Busy, InvalidSpans, Stale, InvalidRequest, MemoryPressure };`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitError {
    Closed,
    Busy,
    /// The host governs under critical memory pressure: the request is refused with 503.
    MemoryPressure,
    InvalidSpans,
    /// Put-back has not reached the device (Living Weights delete pending).
    Stale,
    /// The request does not fit the loaded engine's reported capabilities.
    InvalidRequest,
}

impl fmt::Display for SubmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            SubmitError::Closed => "Closed",
            SubmitError::Busy => "Busy",
            SubmitError::MemoryPressure => "MemoryPressure",
            SubmitError::InvalidSpans => "InvalidSpans",
            SubmitError::Stale => "Stale",
            SubmitError::InvalidRequest => "InvalidRequest",
        })
    }
}

impl std::error::Error for SubmitError {}

/// What a request refused under critical memory pressure says (a 503).
///
/// Upstream: `engine_api.zig:276  pub const pressure_message`.
pub const PRESSURE_MESSAGE: &str = "the system is under critical memory pressure: the server takes no new requests until it eases; retry shortly";

/// What a reply refused or ended for `Stale` says, a submit's error and a queued
/// job's failure alike.
///
/// Upstream: `engine_api.zig:279  pub const stale_message`.
pub const STALE_MESSAGE: &str = "a Living Weights delete could not be put back on the device: send the delete again to retry it, or restart the server";

/// The longest engine refusal message the server keeps; a longer one is cut at a
/// UTF-8 boundary.
///
/// Upstream: `engine_api.zig:282  pub const refusal_bytes`.
pub const REFUSAL_BYTES: usize = 256;

/// Validate the request-wide rules the engine wrapper checks before calling a
/// backend's submit hook.
///
/// Upstream: `engine_api.zig:352  pub fn submit`'s admission checks. The
/// embed/readout payload admission that lives in the lanes crate stays there;
/// this checks the presence and mutual-exclusion rules expressible by the
/// contract crate.
///
/// # Errors
/// `InvalidRequest` when the request and the engine's advertised surfaces
/// disagree.
pub fn validate_submit(info: &Info, request: &Request<'_>) -> Result<(), SubmitError> {
    if request.embedding.is_some() && request.readout.is_some() {
        return Err(SubmitError::InvalidRequest);
    }
    let generates = |request: &Request<'_>| {
        info.text_generation
            || request.max_tokens != 0
            || request.drafts
            || request.sampling.is_some()
            || request.structure.is_some()
            || request.logprobs.is_some()
            || request.prompt_logprobs.is_some()
            || !request.images.is_empty()
            || !request.decode_spans.is_empty()
    };
    if request.readout.is_some() {
        if info.readouts.is_none() || generates(request) {
            return Err(SubmitError::InvalidRequest);
        }
    } else if request.embedding.is_some() {
        if info.embeddings.is_none() || generates(request) {
            return Err(SubmitError::InvalidRequest);
        }
    } else if info.embeddings.is_some() || info.readouts.is_some() {
        return Err(SubmitError::InvalidRequest);
    }
    Ok(())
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
    /// Upstream: `engine_api.zig:339  vtable.encode_voice`.
    fn encode_voice(&self, _wav: &[u8]) -> Result<Vec<[i32; 10]>, EncodeVoiceError> {
        Err(EncodeVoiceError::Failed)
    }

    /// The concrete backend behind this contract object, for optional host
    /// ports the dependency-free contract crate cannot name (the Myelin
    /// control surface on a `LaneHost`). Default: an opaque unit, so
    /// existing engines and test stubs need no change.
    fn as_any(&self) -> &dyn std::any::Any {
        &()
    }

    /// The engine's refusal of a whole request: the returned message, up to
    /// `REFUSAL_BYTES`; None: accepted.
    ///
    /// Upstream: `engine_api.zig:434  pub fn refusal`.
    fn refusal(&self, _request: &Request<'_>, _out: &mut [u8]) -> Option<String> {
        None
    }

    /// An engine-thread question about kept states (`/v1/imprint`,
    /// `/v1/prompt_cache/flush`): the ask is the concrete
    /// `tensorfold_lanes::rows_ask::Queued` type-erased so the contract crate
    /// stays dependency-free; false when the engine keeps no such states.
    ///
    /// Upstream: `engine_api.zig:331  vtable.imprint` and `:406 pub fn imprintAsk`.
    fn imprint(&self, _ask: Box<dyn std::any::Any + Send + Sync>) -> bool {
        false
    }

    /// Finishes the engine's disk writes before the process ends; a no-op
    /// where it keeps none.
    ///
    /// Upstream: `engine_api.zig:412  pub fn drain`.
    fn drain(&self) {}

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

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: every Info field carries its upstream default value.
    #[test]
    fn info_extended_defaults_match_engine_api() {
        let i = Info::default();
        assert_eq!(i.draft_kv, None);
        assert_eq!(i.benchmark_ranks, Some(1));
        assert_eq!(i.benchmark_group, None);
        assert_eq!(i.reported_context_window, None);
        assert_eq!(i.prefill_step, 0);
        assert_eq!(i.prefill_min_chunk, 256);
        assert_eq!(i.prompt_cache_capacity, None);
        assert_eq!(i.policy, "");
        assert_eq!(i.cuda_pool_after_warmup, None);
        assert_eq!(i.structured_states, StructuredStates::Shared);
        assert_eq!(i.draft_sources, DraftSources::default());
        assert_eq!(i.decode_share, None);
        assert_eq!(i.default_decode_share, None);
        assert!(i.audio.is_none());
        assert!(i.admit.is_none() && i.ledger.is_none() && i.witness.is_none());
        assert_eq!(i.name, "lanes");
        assert_eq!(i.lanes, 1);
        assert!(i.text_generation && i.thinking_budget && i.reasoning);
        assert!(!i.loop_guard && !i.answer_limit);
        // ofLanes flips exactly the two flags lane streams enforce themselves.
        let lanes = i.clone().of_lanes();
        assert!(lanes.loop_guard && lanes.answer_limit);
        assert!(!i.loop_guard && !i.answer_limit);
        assert_eq!(lanes.name, i.name);
    }

    /// Port-added: the draft/structured enums round-trip their Zig tag names.
    #[test]
    fn draft_and_structured_tags_round_trip() {
        for d in [
            KvDtype::Bf16,
            KvDtype::F16,
            KvDtype::Fp8,
            KvDtype::Fp8Bf16,
        ] {
            assert_eq!(KvDtype::parse(d.name()), Some(d));
        }
        for s in [KvScope::Stream, KvScope::StreamLimit, KvScope::Rank] {
            assert_eq!(KvScope::parse(s.name()), Some(s));
        }
        for s in [StructuredStates::Shared, StructuredStates::Own] {
            assert_eq!(StructuredStates::parse(s.name()), Some(s));
        }
        assert_eq!(DraftKv::default().scope, KvScope::Stream);
        assert_eq!(DraftKv::default().dtype, KvDtype::Bf16);
    }

    /// Port-added: the submit wrapper's contract-level admission checks.
    #[test]
    fn validate_submit_checks_mutual_exclusion_and_surfaces() {
        let mut info = Info::default();
        let plain = Request::default();
        assert_eq!(validate_submit(&info, &plain), Ok(()));

        let embedding = Request {
            embedding: Some(Feature::new(())),
            ..Request::default()
        };
        assert_eq!(
            validate_submit(&info, &embedding),
            Err(SubmitError::InvalidRequest)
        );
        info.embeddings = Some(Feature::new(()));
        assert_eq!(
            validate_submit(&info, &embedding),
            Err(SubmitError::InvalidRequest)
        );
        info.text_generation = false;
        let generation = Request {
            max_tokens: 4,
            ..Request::default()
        };
        assert_eq!(
            validate_submit(&info, &generation),
            Err(SubmitError::InvalidRequest)
        );
        let batch = Request {
            embedding: Some(Feature::new(())),
            drafts: false,
            ..Request::default()
        };
        assert_eq!(validate_submit(&info, &batch), Ok(()));

        let readout = Request {
            readout: Some(Feature::new(())),
            drafts: false,
            ..Request::default()
        };
        assert_eq!(
            validate_submit(&Info::default(), &readout),
            Err(SubmitError::InvalidRequest)
        );
        let readout_info = Info {
            text_generation: false,
            readouts: Some(Feature::new(())),
            ..Info::default()
        };
        assert_eq!(validate_submit(&readout_info, &readout), Ok(()));
        let both = Request {
            embedding: Some(Feature::new(())),
            readout: Some(Feature::new(())),
            drafts: false,
            ..Request::default()
        };
        assert_eq!(
            validate_submit(&readout_info, &both),
            Err(SubmitError::InvalidRequest)
        );
        let readout_generation = Request {
            readout: Some(Feature::new(())),
            drafts: false,
            max_tokens: 1,
            ..Request::default()
        };
        assert_eq!(
            validate_submit(&readout_info, &readout_generation),
            Err(SubmitError::InvalidRequest)
        );
        let readout_drafting = Request {
            readout: Some(Feature::new(())),
            ..Request::default()
        };
        assert_eq!(
            validate_submit(&readout_info, &readout_drafting),
            Err(SubmitError::InvalidRequest)
        );
    }

    /// Port-added: Explain carries the optional context and maps a static
    /// error through its callback; the refusal constants are exact.
    #[test]
    fn explain_callback_and_refusal_messages() {
        fn words(
            _ctx: Option<*mut std::ffi::c_void>,
            err: &(dyn std::error::Error + 'static),
        ) -> Option<String> {
            Some(format!("backend: {err}"))
        }
        let explain = Explain {
            ctx: None,
            text: words,
        };
        assert_eq!(
            explain.words(&std::fmt::Error),
            Some("backend: an error occurred when formatting an argument".to_string())
        );
        assert_eq!(
            PRESSURE_MESSAGE,
            "the system is under critical memory pressure: the server takes no new requests until it eases; retry shortly"
        );
        assert_eq!(
            STALE_MESSAGE,
            "a Living Weights delete could not be put back on the device: send the delete again to retry it, or restart the server"
        );
        assert_eq!(REFUSAL_BYTES, 256);
        assert_eq!(SubmitError::Stale.to_string(), "Stale");
        assert_eq!(SubmitError::InvalidRequest.to_string(), "InvalidRequest");
    }
}
