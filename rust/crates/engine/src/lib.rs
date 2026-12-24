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
pub mod image;
pub mod learn;
pub mod logprob;
pub mod request;
pub mod sampling;
pub mod video;
pub mod vision;

pub use backend::{Backend, NoneBackend, Open, Opened};
pub use decision::Decision;
pub use engine::{
    Capability, DecideError, Engine, EventSink, Feature, Info, Memory, PromptCachePlan,
    PromptCacheSource, Rerank, ScoreError, SpeechInfo, Status, SubmitError,
};
pub use event::{Event, Finished, Reason, Stats};
pub use image::{
    ImageInfo, ImageObserver, ImagePreview, ImageRequest, ImageResult, ImageSubmitError, LoraPick,
};
pub use learn::{
    LearnError, LearnEvent, LearnReport, LearnRequest, LearnSink, Learner, LearnerStep,
    OwnedExample, OwnedLesson, QueuedLesson, SinkRef,
};
pub use logprob::{LogprobRow, MAX_TOP, ROW_WORDS};
pub use request::{CallGate, Request, Span, StopCheck, Structure, StructureKind};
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

/// A checkpoint family an engine reads: its config `model_type` and weight formats, as gate
/// entries name them.
///
/// Upstream: `engine_api.zig:160  pub const Family = struct { model_type, formats };`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Family {
    pub model_type: &'static str,
    pub formats: &'static [&'static str],
}
