//! tensorfold-engine: the contract between a TensorFold server and the engines it drives.
//!
//! This crate is a port of the Zig engine's `zig/src/core/engine_api.zig` (upstream commit on
//! the `main` branch of TensorFold 1.0.4). Every type here carries a comment naming the Zig
//! declaration it mirrors; when porting more subsystems, keep the two in step.
//!
//! The crate has no dependencies beyond std, sha2 (for `sampling::seed_for`) and serde_json
//! (for `vision::declared`), close to the upstream module, which depends only on std and the
//! lanes types it re-exports.
//!
//! Module mappings for `engine_api.zig` re-exports that live in other crates (not duplicated
//! here): `Benchmark` → `tensorfold_core::benchmark_info::Snapshot`; `HealthSource`,
//! `MemorySource`, `Status` → `tensorfold_core::engine_status`; `Admit` / `Ledger` →
//! `tensorfold_core::engine_admission`; `MemoryOp` / `MemoryResult` / `MemoryController` /
//! `MemorySnapHandle` → `tensorfold_core::memory_api`; `MyelinMode` / `MyelinInstallSpec` /
//! `MyelinApi` / `MyelinHook` → `tensorfold_core::myelin_api`; `load_ledger` →
//! `tensorfold_core::load_ledger`; `kv_ledger` → `tensorfold_core::kv_ledger`; `pocket_audit` →
//! this crate's `pocket_audit`; `grammar` / `pocket_usage` / `embedding` / `readout` →
//! `tensorfold_lanes`; `Lone` / `LoneHooks` (`engine_lone.zig`) →
//! `tensorfold_lanes::lane_host::{LoneDriver, LoneHooks}`; `ocr.html` →
//! `tensorfold_core::ocr_html`; `speech_guard` → `tensorfold_core::speech_guard`.

pub mod backend;
pub mod capabilities;
pub mod decision;
pub mod engine;
pub mod event;
pub mod grammar_time;
pub mod image;
pub mod learn;
pub mod logprob;
pub mod ocr;
pub mod open;
pub mod pocket_audit;
pub mod request;
pub mod sampling;
pub mod speech;
pub mod stream;
pub mod video;
pub mod vision;

pub use backend::{Backend, NoneBackend, Opened};
pub use decision::Decision;
pub use engine::{
    Capability, CudaPoolSizing, DecideError, DraftKv, DraftNamed, DraftSources, Engine,
    EventSink, Explain, Feature, Info, KvDtype, KvScope, Memory, PromptCacheCapacity,
    PromptCachePlan, PromptCacheSource, Rerank, ScoreError, SpeechInfo, Status, StructuredStates,
    SubmitError, PRESSURE_MESSAGE, REFUSAL_BYTES, STALE_MESSAGE, validate_submit,
};
pub use event::{
    Event, FailureCode, Finished, Progress, PromptCacheReason, PromptCacheWhy, Reason, Stats,
};
pub use grammar_time::{GrammarTimeSum, Round as GrammarTimeRound, Sum as GrammarSum};
pub use ocr::{Error as OcrError, Geometry, Kind as OcrKind, Ocr, OcrBlock, ParseError as OcrParseError, Quad};
pub use open::{EmbeddingResidency, Family, Given, Open, Precision, Spill};
pub use image::{
    ImageInfo, ImageObserver, ImagePreview, ImageRequest, ImageResult, ImageSubmitError, LoraPick,
};
pub use learn::{
    Example, LearnError, LearnEvent, LearnPhase, LearnProgress, LearnReport, LearnRequest,
    LearnSink, Learner, LearnerStep, Neuron, NeuronKey, OwnedExample, OwnedLesson, QueuedLesson,
    Shrink, SinkRef, Step,
};
pub use pocket_audit::{OwnedAudit, Peak, Peaks, Probe};
pub use logprob::{LogprobRow, MAX_TOP, ROW_WORDS};
pub use request::{
    CallGate, CodecError, CopyCodec, Request, Span, StopCheck, Structure, StructureKind,
};
pub use speech::{
    EncodeVoiceError, SpeechRequest, SpeechResult, SpeechSubmitError,
};
pub use sampling::{
    ChooseScratch, Penalties, Sampling, choose, choose_with_scratch, key_bits, mix,
    pairwise_sum, sample_seed_for, uniform,
};
pub use stream::{Audio, Image};
pub use video::{
    VideoError, VideoInfo, VideoObserver, VideoProgress, VideoRequest, VideoResult,
    VideoSubmitError,
};
pub use vision::{
    AudioOffer, FrameSink, ImageShare, Piece, PreparedAudio, PreparedImage, PreparedVideo, Size,
    VideoOffer, VideoSource, Vision, VisionOpen,
};

/// The server's name for one request, unique while the process lives.
///
/// Upstream: `engine_api.zig:7  pub const Id = u64;`
pub type Id = u64;
