//! tensorfold-engine: the contract between a TensorFold server and the engines it drives.
//!
//! This crate is a port of the Zig engine's `zig/src/core/engine_api.zig` (upstream commit on
//! the `main` branch of TensorFold 1.0.4). Every type here carries a comment naming the Zig
//! declaration it mirrors; when porting more subsystems, keep the two in step.
//!
//! The crate has no dependencies beyond std, sha2 (for `sampling::seed_for`) and serde_json
//! (for `vision::declared`), close to the upstream module, which depends only on std and the
//! lanes types it re-exports.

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
pub mod request;
pub mod sampling;
pub mod speech;
pub mod video;
pub mod vision;

pub use backend::{Backend, NoneBackend, Opened};
pub use decision::Decision;
pub use engine::{
    Capability, DecideError, Engine, EventSink, Feature, Info, Memory, PromptCachePlan,
    PromptCacheSource, Rerank, ScoreError, SpeechInfo, Status, SubmitError,
};
pub use event::{
    Event, Finished, PromptCacheReason, PromptCacheWhy, Reason, Stats,
};
pub use grammar_time::{GrammarTimeSum, Round as GrammarTimeRound, Sum as GrammarSum};
pub use ocr::{Error as OcrError, Geometry, Kind as OcrKind, Ocr, OcrBlock, ParseError as OcrParseError, Quad};
pub use open::{EmbeddingResidency, Family, Given, Open, Precision, Spill};
pub use image::{
    ImageInfo, ImageObserver, ImagePreview, ImageRequest, ImageResult, ImageSubmitError, LoraPick,
};
pub use learn::{
    LearnError, LearnEvent, LearnReport, LearnRequest, LearnSink, Learner, LearnerStep,
    OwnedExample, OwnedLesson, QueuedLesson, SinkRef,
};
pub use logprob::{LogprobRow, MAX_TOP, ROW_WORDS};
pub use request::{CallGate, Request, Span, StopCheck, Structure, StructureKind};
pub use speech::{
    EncodeVoiceError, SpeechRequest, SpeechResult, SpeechSubmitError,
};
pub use sampling::{
    ChooseScratch, Sampling, choose, choose_with_scratch, key_bits, mix, pairwise_sum,
    sample_seed_for, uniform,
};
pub use video::{
    VideoError, VideoInfo, VideoObserver, VideoProgress, VideoRequest, VideoResult,
    VideoSubmitError,
};

/// The server's name for one request, unique while the process lives.
///
/// Upstream: `engine_api.zig:7  pub const Id = u64;`
pub type Id = u64;
